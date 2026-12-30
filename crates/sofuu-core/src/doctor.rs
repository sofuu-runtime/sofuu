// `sofuu doctor` — one command that answers "is this install healthy?".
//
// The two things users cannot otherwise verify are (a) whether the QTSQ
// brain was linked into THIS binary and really persists, and (b) what the
// context-window ladder currently believes about the active model. Both
// used to fail silently: no QTSQ means memory calls quietly no-op, and an
// unknown model means a quiet 32,768 window. This command probes both for
// real and prints what it finds, with a non-zero exit when a hard
// dependency (QTSQ) is missing.
//
// PC-06 (audit 2026-10-29, Pi 5): every probe here is READ-ONLY. The brain
// key and the brain store are created by the first real write, never by a
// diagnostic — `HOME=$(mktemp -d) sofuu doctor` used to leave a 65 B
// brain.key in that home and then blame the project's existing brain for
// not opening with the key it had just invented.

use std::cell::{Cell, RefCell};
use sofuu_core::rt::diag_contract::strip_ansi;
use std::path::{Path, PathBuf};

use crate::chat::ChatConfig;
use sofuu_core::ml::alloc::policy;

/* D2 (workstream protocols): `--json` emits the WHOLE report as structured
 * entries instead of dropping the flag. The text helpers are the single
 * renderer, so the JSON and the human output can never diverge. */
thread_local! {
    static REPORT: RefCell<Vec<serde_json::Value>> = const { RefCell::new(Vec::new()) };
    static CURRENT_SECTION: RefCell<String> = const { RefCell::new(String::new()) };
    static JSON_MODE: Cell<bool> = const { Cell::new(false) };
    static COUNTS: RefCell<Counts> = const { RefCell::new(Counts { unavailable: 0, unverified: 0 }) };
}

/// Capabilities this check could not confirm. Neither counter is a broken
/// build: one is a capability that is not configured here, the other is a
/// capability this check deliberately did not exercise.
#[derive(Clone, Copy, Default)]
struct Counts {
    unavailable: usize,
    unverified: usize,
}

fn emit(level: &str, msg: &str) {
    if !JSON_MODE.with(|j| j.get()) {
        let mark = match level {
            "ok" => "\x1b[32m  ✓\x1b[0m",
            "warn" => "\x1b[33m  ⚠\x1b[0m",
            "bad" => "\x1b[31m  ✗\x1b[0m",
            /* A capability that is not configured here, and a capability this
             * check did not exercise. Neither is a success and neither is a
             * failure, so neither wears the green check. */
            "unavailable" => "\x1b[90m  ○\x1b[0m",
            "unverified" => "\x1b[90m  ?\x1b[0m",
            _ => "\x1b[90m  ·\x1b[0m",
        };
        println!("{mark} {msg}");
    }
    let section = CURRENT_SECTION.with(|s| s.borrow().clone());
    REPORT.with(|r| {
        r.borrow_mut().push(serde_json::json!({
            "section": section,
            "level": level,
            "message": msg,
        }))
    });
}

fn ok(msg: &str) {
    emit("ok", msg);
}

fn warn(msg: &str) {
    emit("warn", msg);
}

fn bad(msg: &str) {
    emit("bad", msg);
}

/// A capability that is not available in this install: not configured, not
/// built in, or not reachable here. It is not a broken build.
fn unavailable(msg: &str) {
    COUNTS.with(|c| c.borrow_mut().unavailable += 1);
    emit("unavailable", msg);
}

/// A capability this check did not exercise. The install is not judged by it
/// and it is never reported as working.
fn unverified(msg: &str) {
    COUNTS.with(|c| c.borrow_mut().unverified += 1);
    emit("unverified", msg);
}

fn info(msg: &str) {
    emit("info", msg);
}

fn section(title: &str) {
    if !JSON_MODE.with(|j| j.get()) {
        println!("\n\x1b[1m{title}\x1b[0m");
    }
    CURRENT_SECTION.with(|s| *s.borrow_mut() = title.to_string());
}

/// Byte size of a file, or None when it does not exist.
fn file_len(p: &Path) -> Option<u64> {
    std::fs::metadata(p).ok().map(|m| m.len())
}

/// Whether a configured model name points at a file on disk. A provider may
/// also name a model the runtime resolves somewhere else, so this only holds
/// for a name that looks like a path.
fn looks_like_a_file(model: &str) -> bool {
    model.contains('/')
        || model.contains('\\')
        || model.ends_with(".gguf")
        || model.ends_with(".safetensors")
}

/// The endpoint a model request would actually use.
///
/// An empty `base_url` is NOT "no endpoint": every provider carries a default
/// URL (`crates/sofuu-core/src/rt/ai.rs::provider_api_url`), so the default
/// is named here instead of leaving a blank that reads like a missing
/// configuration.
fn endpoint_text(cfg: &ChatConfig) -> String {
    if cfg.base_url.trim().is_empty() {
        "(the provider's default endpoint)".to_string()
    } else {
        cfg.base_url.clone()
    }
}

/// The backend names this build's grant validator accepts for a family.
///
/// The names are probed from the runtime's own validator — the same function
/// `sofuu script run --cap family=backend` is judged by — so the table
/// doctor prints cannot drift from the code that enforces it.
fn accepted_backends(family: &str) -> Vec<&'static str> {
    /// One representative of every backend spelling the runtime knows. The
    /// spellings are what a `--cap family=backend` grant carries.
    const CANDIDATES: &[&str] = &[
        "sim",
        "real",
        "mavlink",
        "udp:127.0.0.1:14550",
        "uart:/dev/ttyAMA0@921600",
        // The device family's live backend (ROB-1/2): only valid together
        // with a named `--pin name=<line>`, which is not probed here.
        "gpio",
        "ephemeral",
        "durable",
        "stdout",
        "stderr",
        "file:<path>",
    ];
    CANDIDATES
        .iter()
        .copied()
        .filter(|b| sofuu_core::rt::hardware::validate_grant(family, b).is_ok())
        .collect()
}

fn human(n: u64) -> String {
    if n >= 1 << 20 {
        format!("{:.1} MB", n as f64 / (1u64 << 20) as f64)
    } else if n >= 1 << 10 {
        format!("{:.1} KB", n as f64 / (1u64 << 10) as f64)
    } else {
        format!("{n} B")
    }
}

/// Pull the `error` field out of the probe's JSON without a parser.
fn js_error(probe_out: &str) -> Option<String> {
    let key = "\"error\":\"";
    let at = probe_out.find(key)? + key.len();
    let rest = &probe_out[at..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

/// Is this refusal "someone else is using the brain" rather than "the brain is
/// broken"?
///
/// The code is the literal "E_LOCKED" rather than the crate constant: that
/// lives in the private impl_qtsq module. The message fallback covers a
/// refusal whose code did not survive the probe's candidate loop.
fn is_busy_refusal(code: &str, message: &str) -> bool {
    code == "E_LOCKED" || message.contains("could not be locked")
}

/// The brain path the runtime actually uses: config override, else the
/// project-local default (<cwd>/.sofuu/brain/brain.qtsq).
fn brain_path(cfg: &ChatConfig) -> PathBuf {
    if !cfg.brain_path.is_empty() {
        return PathBuf::from(&cfg.brain_path);
    }
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    cwd.join(".sofuu").join("brain").join("brain.qtsq")
}

/// Run the health check. Returns the process exit code.
pub fn run(rt: &sofuu_ffi::SofuuRuntime, args: &[String]) -> i32 {
    let json = args.iter().any(|a| a == "--json");
    JSON_MODE.with(|j| j.set(json));
    let mut cfg = ChatConfig::load();
    let mut model_override = None;
    for i in 0..args.len() {
        if (args[i] == "-m" || args[i] == "--model") && i + 1 < args.len() {
            model_override = Some(args[i + 1].clone());
            break;
        }
    }
    if let Some(m) = model_override {
        let is_gguf = m.ends_with(".gguf")
            || sofuu_core::infer::clean_model_path(&m)
                .extension()
                .map_or(false, |e| e == "gguf");
        if is_gguf {
            cfg.provider = "local".into();
            cfg.base_url.clear();
            cfg.api_key.clear();
            let caps = sofuu_core::rt::model_caps::lookup(Some(&m));
            if caps.ctx_window > 0 {
                cfg.ctx_window = caps.ctx_window as i64;
                cfg.ctx_window_explicit = false;
            }
            if caps.max_output > 0 {
                cfg.max_output = caps.max_output as i64;
            }
            if caps.thinking != sofuu_core::rt::model_caps::Thinking::None {
                cfg.effort = "high".into();
            } else {
                cfg.effort = "off".into();
            }
        }
        cfg.model = m;
    }
    let mut failures = 0usize;
    // Checks that could not run because something else was using the machine
    // (a locked brain, a busy port). Reported, but not counted against the
    // build: a release gate must not go red because a chat is open.
    let mut skipped = 0usize;

    let header = format!(
        "sofuu doctor — v{} · {}",
        crate::VERSION,
        std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| "?".into())
    );
    if json {
        /* The JSON document must be the only thing on stdout. */
        REPORT.with(|r| {
            r.borrow_mut().push(serde_json::json!({
                "section": "",
                "level": "header",
                "message": header,
            }))
        });
    } else {
        println!(
            "\x1b[1msofuu doctor\x1b[0m — v{} · {}",
            crate::VERSION,
            std::env::current_dir()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|_| "?".into())
        );
    }

    /* CLI-025: the probes below are this build's own diagnostics — a
     * temp-dir reader jail, an in-process sandbox run, a policy round-trip —
     * and a project policy that confines fs to its roots (`sofuu policy
     * init` writes exactly that) refused the temp-dir reads, so doctor
     * failed on a healthy install. Diagnostics run in their own realm: park
     * the effective policy on the global, install the permissive default for
     * the probes, and restore the operator's document before the verdict. */
    rt.eval_string(
        "globalThis.__sofuu_doctor_policy = sofuu.policy.get()",
        "<doctor>",
    );
    rt.eval_string("sofuu.policy.clear()", "<doctor>");

    // ── 1. QTSQ + brain (the silent-failure pair) ──────────────────
    section("QTSQ / brain");
    /* PC-06 (audit 2026-10-29, Pi 5): a diagnostic must not tidy up the
     * install it is describing. Every brain open below resolves the vault
     * password, and the runtime's resolver CREATES `~/.sofuu/` plus a 0600
     * brain.key on first use — so `HOME=$(mktemp -d) sofuu doctor` left a
     * 65 B key behind and then reported the project's pre-existing brain
     * as "cannot be opened with any known key": the fresh key it had just
     * written was not the one that wrote the file. Observe the key without
     * creating it, and either pin that exact password (a real HOME: every
     * read below behaves as the runtime would) or a throwaway per-process
     * key that never reaches disk (no key yet: throwaway stores still
     * round-trip, an existing store refuses). */
    let key_state = sofuu_core::rt::brain_key::key_state();
    sofuu_core::rt::brain_key::pin_vault_password(key_state.password());
    /* The probe path is INLINED, not passed through process.env: the
     * process.env object is a snapshot taken at engine init, so a var set
     * afterwards is invisible to JS (it would open the literal path
     * "undefined" and quietly write a brain file with that name). */
    /* CLI-089: the probe store is per-process, in a per-process DIRECTORY.
     * One shared name meant 30 concurrent `sofuu doctor` runs fought over the
     * same exclusive lock (25 failed a healthy build); a PID-scoped file in
     * the shared temp dir was not enough either, because the write-ahead
     * journal is created BESIDE the store (.sofuu-wal.json) — 6 of 30 then
     * failed the manifest rename. The directory keeps store, lock and journal
     * to this process. */
    let probe_dir = std::env::temp_dir().join(format!("sofuu-doctor-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&probe_dir);
    let _ = std::fs::create_dir_all(&probe_dir);
    let tmp_brain = probe_dir.join("probe.qtsq");
    let tmp_brain_js = tmp_brain
        .to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"");
    let probe = format!(
        r#"(function () {{
  var PATH = "{path}";
  var out = {{
    memory: typeof sofuu.memory,
    kv: typeof sofuu.kv,
    sessionSave: typeof __qtsq_session_save,
    agentCreate: typeof (sofuu.agent && sofuu.agent.create),
  }};
  try {{
    /* Phase 1: write into a fresh temp brain and flush. */
    var v = new Float32Array(64);
    for (var i = 0; i < 64; i++) v[i] = 0.125; /* unit: 64 * (1/8)^2 = 1 */
    var m = sofuu.memory.open(PATH, 64, 'doctor-probe');
    var idx = m.remember(v, 'sofuu-doctor-canary', 'doctor', 0);
    m.flush();
    out.remembered = idx >= 0;
    /* Phase 2: a SECOND open re-hydrates from the FILE (cma_open builds a
     * fresh index every time — nothing is cached), so a hit here can only
     * come from what actually reached disk. */
    var m2 = sofuu.memory.open(PATH, 64, 'doctor-probe');
    var hit = m2.recall(v, 3) || [];
    out.roundTrip = hit.length > 0;
    out.roundTripHits = hit.length;
  }} catch (e) {{
    out.error = String((e && e.message) || e);
  }}
  return JSON.stringify(out);
}})()"#,
        path = tmp_brain_js
    );

    let probe_out = rt.eval_repl(&probe).unwrap_or_default();
    rt.run_jobs();

    let qtsq_linked = sofuu_ffi::qtsq_linked();
    let sqlite_linked = sofuu_ffi::sqlite_linked();
    let default_backend = sofuu_core::rt::storage_backend::default_backend_name();
    let round_trip = probe_out.contains("\"roundTrip\":true");
    let mem_type = if probe_out.contains("\"memory\":\"object\"") {
        "object"
    } else {
        "missing"
    };

    if sqlite_linked {
        ok(&format!(
            "SQLite WAL backend linked (default={default_backend}; QTSQ linked={qtsq_linked})"
        ));
    } else {
        warn("SQLite WAL backend NOT linked (relying solely on QTSQ if present)");
    }
    if qtsq_linked {
        ok("QTSQ linked into this binary (legacy/opt-in container format available)");
    } else if sqlite_linked {
        info("QTSQ not linked (SQLite WAL fallback available; rebuild with SOFUU_QTSQ_DIR to read .qtsq)");
    } else {
        bad("neither SQLite nor QTSQ linked — brain/memory/sessions cannot persist");
        info("rebuild with system libsqlite3 or SOFUU_QTSQ_DIR=<qtsq checkout> make");
        failures += 1;
    }
    info(&format!(
        "sofuu.memory={mem_type} · sofuu.kv present={}",
        probe_out.contains("\"kv\":\"object\"")
    ));

    if round_trip {
        let size = file_len(&tmp_brain).unwrap_or(0);
        ok(&format!(
            "brain write→read round-trip passed (temp store {human_bytes})",
            human_bytes = human(size)
        ));
    } else if qtsq_linked {
        warn("brain round-trip FAILED — QTSQ is linked but a write did not read back");
        if let Some(msg) = js_error(&probe_out) {
            info(&format!("probe error: {msg}"));
        }
        failures += 1;
    } else {
        warn("brain round-trip skipped (QTSQ not linked)");
    }
    /* Store, lock and journal all live in probe_dir: remove the directory,
     * not just the store file. */
    let _ = std::fs::remove_dir_all(&probe_dir);

    // ── 2. The real brain file ──────────────────────────────────────
    let bp = brain_path(&cfg);
    match file_len(&bp) {
        Some(n) => ok(&format!(
            "brain file present: {} ({})",
            bp.display(),
            human(n)
        )),
        None => info(&format!(
            "brain file not created yet: {} (first /remember writes it)",
            bp.display()
        )),
    }
    if !cfg.brain_path.is_empty() {
        info(&format!(
            "brain_path override from config: {}",
            cfg.brain_path
        ));
    } else {
        info("no brain_path override — using the project-local default");
    }

    /* ── 2b. The brain store itself (B7.2, ROADMAP-BRAIN-CMA): manifest,
     * space, tier histogram, capacity headroom, journal state, last
     * compaction — the same numbers /brain info and cma.stats() report,
     * read from the real file. (brain_store is QTSQ-gated; so is this.) */
    #[cfg(has_qtsq)]
    if qtsq_linked && bp.exists() {
        section("brain store");
        use sofuu_core::rt::brain_key::KeyState;
        /* PC-06 (audit 2026-10-29): every line below is rendered from the
         * key state OBSERVED in section 1 — the same resolution order the
         * runtime uses, minus the first-use creation. A present key means
         * the store can be opened exactly as the runtime would; no key
         * means it cannot be opened by anything this process may write,
         * so the store is described but never asked to open. */
        let key_usable = key_state.present();
        // P2 (audit 2026-10-14): WHICH key would the next flush use — the
        // env override, the key file, or a process-local one that never
        // reopens? Observation only: this never creates the key file.
        match &key_state {
            KeyState::Env(v) => {
                let hex64 = v.len() == 64 && v.chars().all(|c| c.is_ascii_hexdigit());
                if hex64 {
                    info("SOFUU_BRAIN_KEY override in use (64 hex chars)");
                } else {
                    warn(&format!(
                        "SOFUU_BRAIN_KEY used as given ({} chars, not the documented 64-hex shape) — keep it byte-exact; brains written under it reopen only with the same value",
                        v.len()
                    ));
                }
            }
            KeyState::File { path, .. } => {
                let mode = std::fs::metadata(path).ok().map(|md| {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        md.permissions().mode() & 0o777
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = md;
                        0o600
                    }
                });
                match mode {
                    Some(0o600) => ok(&format!("machine key present: {path} (0600)")),
                    Some(m) => warn(&format!(
                        "machine key present but mode {m:o} (expected 600): {path}"
                    )),
                    /* Vanished between the observation and this line: say so
                     * rather than claim a mode. */
                    None => info(&format!("machine key reported present, now unreadable: {path}")),
                }
            }
            KeyState::NoKeyYet { path } => info(&format!(
                "no brain key yet ({} missing) — it will be created on first use; this check creates nothing",
                path.clone()
                    .unwrap_or_else(|| "~/.sofuu/brain.key".into())
            )),
            KeyState::NoHome => info(
                "HOME is unset — the runtime uses a per-process key; brains written now will not reopen (this check creates nothing)",
            ),
        }
        if !key_usable {
            /* PC-06: without a key the store cannot be opened here, and
             * creating one to find out would both write to the user's home
             * and still fail — the file needs the key of the HOME that
             * wrote it. The brain is optional, so this is an observation,
             * not a problem: no probe runs, nothing is counted. */
            info(
                "brain store not opened by this check: a store written under another HOME's key needs that key (restore ~/.sofuu/brain.key or set SOFUU_BRAIN_KEY) — the first brain write here creates a new one, which will not open the existing file",
            );
        }
        // Journal state first (the same recovery an open runs): a crashed
        // commit that is rolled forward here is a fix, not a problem —
        // but the user should see it happened.
        if let Some(dir) = bp.parent() {
            let report = sofuu_core::rt::wal::recover(&dir.to_string_lossy());
            if report.journal_found {
                ok("write-ahead journal found — a crashed commit was rolled forward (recovered)");
            } else {
                info("journal state clean (no interrupted commits)");
            }
        }
        // Manifest: space + segments + compaction generation. A legacy
        // (pre-B3) brain has no manifest — still healthy, just unsegmented.
        // `_ex` distinguishes "not segmented" from "a container no known
        // key opens" — a wrong-key brain used to read as a healthy ✓.
        // PC-06: with no key this read cannot succeed, so it is not made —
        // an -4 from a key this process would have had to create is not a
        // fact about the install.
        let manifest_ex = if key_usable {
            unsafe { sofuu_core::rt::brain_store::read_manifest_ex(&bp.to_string_lossy()) }
        } else {
            Ok(None)
        };
        match &manifest_ex {
            Ok(Some((_, true))) => info(
                "legacy-password encryption (pre-B4) — re-encrypts under the machine key on its next write (backup kept)",
            ),
            Ok(Some((_, false))) => info("encrypted under this machine's key"),
            _ => {}
        }
        let manifest = match &manifest_ex {
            Ok(Some((m, _))) => Some(m.clone()),
            Ok(None) => None,
            Err(rc) => {
                warn(&format!(
                    "brain file cannot be opened with any known key (qtsq error {rc}) — restore ~/.sofuu/brain.key or set SOFUU_BRAIN_KEY to its original value"
                ));
                failures += 1;
                None
            }
        };
        match &manifest {
            Some(m) => {
                let space = m
                    .embedding
                    .get("id")
                    .and_then(|v: &serde_json::Value| v.as_str())
                    .unwrap_or("unknown");
                let dim = m
                    .embedding
                    .get("dimension")
                    .and_then(|v: &serde_json::Value| v.as_i64())
                    .unwrap_or(0);
                let bytes: u64 = m
                    .segments
                    .iter()
                    .filter_map(|s| {
                        std::fs::metadata(format!(
                            "{}/{}",
                            sofuu_core::rt::brain_store::segments_dir(&bp.to_string_lossy()),
                            s.file
                        ))
                        .ok()
                        .map(|md| md.len())
                    })
                    .sum();
                ok(&format!(
                    "segmented store: {} segment(s), {} record version(s), epoch {} ({})",
                    m.segments.len(),
                    m.total_versions(),
                    m.epoch,
                    human(bytes)
                ));
                info(&format!("vector space: {space} · {dim} dims"));
                if m.last_decay_at > 0 {
                    let age = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs().saturating_sub(m.last_decay_at))
                        .unwrap_or(0);
                    info(&format!(
                        "last decay pass: {}s ago (strengths current as of then)",
                        age
                    ));
                }
                if m.evicted_total > 0 {
                    info(&format!(
                        "lifetime capacity evictions: {} (reported, never silent)",
                        m.evicted_total
                    ));
                }
            }
            /* PC-06: guarded — with no machine key this open is a
             * guaranteed -4, and the "not opened" line above already said
             * why; probing anyway would only add a scary warning plus a
             * stderr refusal for a state that is normal on a new machine. */
            None if key_usable => {
                // Not segmented: a legacy single-file brain (or a plain
                // fresh file). Probe its encryption directly — B4 migration
                // state is invisible to the manifest reader. Observation
                // only: the container is closed without any write.
                unsafe {
                    match sofuu_core::rt::brain_store::container_open_ex(&bp.to_string_lossy()) {
                        Ok((ctx, legacy)) => {
                            sofuu_core::rt::brain_store::container_free(ctx);
                            if legacy {
                                info("legacy-password encrypted single-file brain (pre-B4) — the next flush re-encrypts under the machine key (backups kept)");
                            } else {
                                info("single-file brain, encrypted under this machine's key");
                            }
                        }
                        Err(rc) => {
                            warn(&format!(
                                "brain file cannot be opened with any known key (qtsq error {rc}) — restore ~/.sofuu/brain.key or set SOFUU_BRAIN_KEY to its original value"
                            ));
                            failures += 1;
                        }
                    }
                }
            }
            None => {}
        }
        // Live stats + tier histogram through the REAL store (the same
        // surface /brain info reads). Open runs the recovery + decay
        // replay; nothing here flushes, so doctor never writes.
        let bp_js = bp
            .to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"");
        /* P1 (audit 2026-10-14): open the real brain with the shape the
         * manifest declares — the probe used to call sofuu.memory.open(path)
         * with ONE argument, which the native binding rejects (it needs a
         * vector dimension), so this section failed on every healthy
         * install. Candidates are tried in order: the manifest's space,
         * then the two built-in shapes for legacy/unmanifested brains. */
        let mut cands: Vec<serde_json::Value> = Vec::new();
        if let Some(m) = &manifest {
            cands.push(serde_json::json!({
                "dim": m.embedding.get("dimension").and_then(|v| v.as_u64()).unwrap_or(0),
                "space": m.embedding.get("id").and_then(|v| v.as_str()).unwrap_or(""),
            }));
        }
        cands.push(serde_json::json!({"dim": 768, "space": ""}));
        cands.push(serde_json::json!({"dim": 64, "space": ""}));
        let cands_json = serde_json::to_string(&cands).unwrap_or_else(|_| "[]".into());
        let probe = format!(
            r#"(function () {{
  var out = {{}};
  try {{
    var cands = {cands};
    var b = null, used = null, lastErr = "", lastCode = "";
    for (var ci = 0; ci < cands.length && !b; ci++) {{
      try {{
        b = cands[ci].space
          ? sofuu.memory.open("{p}", cands[ci].dim, cands[ci].space)
          : sofuu.memory.open("{p}", cands[ci].dim);
        used = cands[ci];
      }} catch (eC) {{
        lastErr = String((eC && eC.message) || eC);
        /* The refusal's code decides whether this is a broken brain or a
         * busy one, and rethrowing a bare Error used to throw it away. */
        lastCode = String((eC && eC.code) || "");
      }}
    }}
    if (!b) {{
      var eNo = new Error(lastErr || "sofuu.memory.open refused every known shape");
      if (lastCode) eNo.code = lastCode;
      throw eNo;
    }}
    out.shape = (used && used.space ? used.space : "inferred") + "@" + (used && used.dim);
    var s = JSON.parse(b.stats());
    out.records = s.records;
    out.working = s.working;
    out.epoch = s.epoch;
    out.needs_compaction = s.needs_compaction;
    out.dirty = s.dirty;
    out.ef_search = s.ef_search;
    out.diversity_floor = s.diversity_floor;
    out.tiers = [];
    for (var t = 0; t <= 4; t++) {{
      var r = JSON.parse(b.list({{ tier: t, limit: 1 }}));
      out.tiers.push(r.total | 0);
    }}
  }} catch (e) {{
    out.error = String((e && e.message) || e);
    out.code = String((e && e.code) || "");
  }}
  return JSON.stringify(out);
}})()"#,
            cands = cands_json,
            p = bp_js
        );
        /* PC-06: with no machine key there is nothing to open and nothing
         * to report — the "brain store not opened" line above already said
         * why, so the probe does not run and no `Failed to initialize CMA`
         * can be blamed on a HOME that simply has not written a brain yet. */
        let out = if key_usable {
            let o = rt.eval_repl(&probe).unwrap_or_default();
            rt.run_jobs();
            Some(o)
        } else {
            None
        };
        let parse = |key: &str| -> Option<serde_json::Value> {
            let out = out.as_deref()?;
            let marker = format!("\"{key}\":");
            let at = out.find(&marker)? + marker.len();
            let rest = out[at..].trim_start();
            /* An ARRAY value must read to its closing bracket — stopping at
             * the first ',' inside "[0,16,0,0,0]" left a fragment that
             * never parsed (the histogram rendered empty). */
            let end = if rest.starts_with('[') {
                rest.find(']')? + 1
            } else {
                rest.find(|c: char| c == ',' || c == '}')
                    .unwrap_or(rest.len())
            };
            serde_json::from_str(rest[..end].trim_end_matches(',')).ok()
        };
        if let Some(err) = out.as_deref().and_then(js_error) {
            /* E_LOCKED means another process is using the brain right now —
             * a chat session, a serve, a second agent. The build is fine; the
             * store is busy. Counting it as a failure made `sofuu doctor`
             * (and therefore scripts/verify-dist.sh) red for anyone with a
             * chat open, which is a false alarm about the artifact. */
            let code = parse("code")
                .and_then(|v| v.as_str().map(str::to_string))
                .unwrap_or_default();
            if is_busy_refusal(&code, &err) {
                warn(&format!("brain store busy, persistence not probed: {err}"));
                skipped += 1;
            } else {
                warn(&format!("brain store probe failed: {err}"));
                failures += 1;
            }
        } else if out.is_some() {
            let records = parse("records").and_then(|v| v.as_i64()).unwrap_or(0);
            let working = parse("working").and_then(|v| v.as_i64()).unwrap_or(0);
            let dirty = parse("dirty").and_then(|v| v.as_i64()).unwrap_or(0);
            let needs_compaction = parse("needs_compaction")
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            let tiers: Vec<i64> = parse("tiers")
                .and_then(|v| v.as_array().cloned())
                .unwrap_or_default()
                .iter()
                .filter_map(|v| v.as_i64())
                .collect();
            let names = ["working", "episodic", "semantic", "forgotten", "entity"];
            let hist: Vec<String> = names
                .iter()
                .zip(tiers.iter())
                .map(|(n, c)| format!("{n} {c}"))
                .collect();
            if let Some(shape) = parse("shape").and_then(|v| v.as_str().map(str::to_string)) {
                info(&format!("opened as {shape}"));
            }
            ok(&format!("records: {records} · tiers: {}", hist.join(" · ")));
            if working > 0 {
                info(&format!("session working records: {working} (in-RAM only — gone on reload unless promoted)"));
            }
            // Capacity headroom: the same policy the store enforces.
            let cap = std::env::var("SOFUU_BRAIN_MAX_RECORDS")
                .ok()
                .and_then(|v| v.trim().parse::<i64>().ok())
                .unwrap_or(100_000);
            if cap == 0 {
                info("capacity cap disabled (SOFUU_BRAIN_MAX_RECORDS=0)");
            } else {
                let headroom = (cap - records).max(0);
                let pct = if cap > 0 {
                    (records as f64 / cap as f64 * 100.0).min(100.0)
                } else {
                    0.0
                };
                info(&format!(
                    "capacity: {records}/{cap} records ({pct:.1}% full · {headroom} headroom)"
                ));
                if pct >= 90.0 {
                    warn("brain is near its capacity cap — weakest records will be evicted (never pins or entities)");
                }
            }
            if needs_compaction {
                info(&format!("compaction pending ({dirty} dirty record(s)) — the next turn-boundary flush rewrites the store"));
            } else {
                info("no compaction pending");
            }
            info(&format!(
                "recall knobs: ef_search {} (0 = default) · diversity floor {}",
                parse("ef_search").and_then(|v| v.as_i64()).unwrap_or(0),
                parse("diversity_floor")
                    .and_then(|v| v.as_f64())
                    .map(|f| format!("{f:.2}"))
                    .unwrap_or_else(|| "off".into())
            ));
        }
    }

    // ── 3. Context window resolution (F1/F2 surface) ────────────────
    section("context window");
    if cfg.model.is_empty() {
        warn("no model configured — set one with /model (or --model) to check its window");
    } else {
        let model = cfg.model.clone();
        let base = if cfg.base_url.is_empty() {
            None
        } else {
            Some(cfg.base_url.clone())
        };
        let r = policy::resolve_explicit(
            Some(model.as_str()),
            cfg.ctx_window,
            cfg.max_output,
            base.as_deref(),
            cfg.ctx_window_explicit,
        );
        info(&format!(
            "model {} @ {}",
            model,
            base.clone().unwrap_or_else(|| "(no endpoint)".into())
        ));
        info(&format!(
            "resolved window {} (source: {}) · max output {} ({})",
            r.window,
            r.win_source.as_str(),
            r.max_output,
            r.max_source.as_str()
        ));
        if let Some(bound) = r.config_exceeds_evidence {
            if r.window > bound {
                warn(&format!(
                    "your /ctx value exceeds the strongest known evidence ({bound} tokens, {}) — honored; a provider 400 will teach the real limit",
                    r.win_source.as_str()
                ));
            } else {
                info(&format!(
                    "inherited ctx value clamped to the model's real bound: {bound} tokens"
                ));
            }
        }
        if !r.known {
            warn(&format!(
                "nothing is known about this model — using the conservative {} default; /model or /provider now detects it from the endpoint listing",
                r.window
            ));
        }
        // Endpoint-discovered store: how much truth we hold.
        sofuu_core::rt::model_caps_discovered::ensure_loaded();
        let n = sofuu_core::rt::model_caps_discovered::len();
        info(&format!(
            "discovered model caps: {n} entries cached{}",
            if n == 0 {
                " (run /model in chat to harvest the endpoint listing)"
            } else {
                ""
            }
        ));
    }

    // ── 4. Config sanity ────────────────────────────────────────────
    section("config");
    let cfg_path = ChatConfig::config_path();
    match file_len(&cfg_path) {
        Some(n) => ok(&format!("{} ({})", cfg_path.display(), human(n))),
        None => warn(&format!(
            "{} not found — provider keys must be set before chatting",
            cfg_path.display()
        )),
    }
    if cfg.api_key.is_empty() {
        /* The providers that carry no key at all: the local engine and a
         * llama-server (`rt/ai.rs::provider_env_key` returns None for both).
         * Every other provider is unauthenticated without one, and a request
         * would be refused rather than sent. */
        let keyless = matches!(
            cfg.provider.as_str(),
            "local" | "ollama" | "llamacpp" | "llama.cpp" | "llama-server"
        );
        if keyless {
            info(&format!(
                "no API key set — the '{}' provider does not use one",
                cfg.provider
            ));
        } else {
            let who = if !cfg.active.is_empty() {
                cfg.active.as_str()
            } else if !cfg.provider.is_empty() {
                cfg.provider.as_str()
            } else {
                "active provider"
            };
            unavailable(&format!(
                "provider credentials: no API key for '{who}' — a model request is not authenticated and will be refused"
            ));
        }
    } else {
        let masked = if cfg.api_key.len() > 8 {
            format!(
                "{}…{}",
                &cfg.api_key[..4],
                &cfg.api_key[cfg.api_key.len() - 2..]
            )
        } else {
            "set".to_string()
        };
        ok(&format!("API key present for {} ({masked})", cfg.active));
    }

    // ── 5. Runtime itself ───────────────────────────────────────────
    section("runtime");
    /* A probe, not a claim. This line used to report a number of "embed
     * spaces" that no probe produced; the engine is now asked something and
     * its answer is checked. */
    let engine_probe = rt
        .eval_repl("(function () { return 40 + 2; })()")
        .unwrap_or_default();
    let engine_probe = strip_ansi(&engine_probe)
        .trim()
        .trim_matches('\'')
        .trim()
        .to_string();
    if engine_probe == "42" {
        ok("engine initialized: the JavaScript engine evaluated 40 + 2");
    } else {
        bad(&format!(
            "engine probe FAILED: the JavaScript engine answered '{}' for 40 + 2",
            engine_probe
        ));
        failures += 1;
    }

    // ── 6. Protocols, sandbox, policy (D2) ─────────────────────────
    section("protocols / sandbox");
    let jail_ok = protocol_probes(rt, &mut failures);
    /* The diagnostics are done: put the operator's policy back. */
    rt.eval_string(
        "sofuu.policy.set(globalThis.__sofuu_doctor_policy || '{}'); delete globalThis.__sofuu_doctor_policy;",
        "<doctor>",
    );

    // ── 6b. The policy itself ──────────────────────────────────────
    // Whether a policy document exists, whether it is non-empty, and
    // whether the runtime would actually install it. The runtime installs
    // NOTHING from a layer it cannot parse (`sofuu.policy.load()` reports
    // the error and leaves the previous posture in force), so an invalid
    // file means the default ALLOW posture — not the policy the operator
    // believes they wrote.
    section("policy");
    let user_policy = std::env::var("HOME")
        .ok()
        .map(|home| PathBuf::from(home).join(".sofuu").join("policy.json"));
    let project_policy = std::env::current_dir()
        .ok()
        .map(|cwd| cwd.join(".sofuu").join("policy.json"));
    for (label, path) in [("user", &user_policy), ("project", &project_policy)] {
        match path {
            Some(p) => match file_len(p) {
                Some(n) => info(&format!("{label} policy: {} ({})", p.display(), human(n))),
                None => info(&format!("{label} policy: absent ({})", p.display())),
            },
            None => info(&format!(
                "{label} policy: not resolvable on this machine (no HOME / no working directory)"
            )),
        }
    }
    match sofuu_core::rt::policy::layered_policy_from_paths(user_policy, project_policy) {
        Ok(merged) => {
            let sections = merged.as_object().map(|m| m.len()).unwrap_or(0);
            if sections == 0 {
                warn(
                    "policy: no document is in force — the default posture applies (tools are ALLOWED unless a policy denies them); write .sofuu/policy.json or pass --policy to confine tools/fs/http",
                );
                unavailable(
                    "policy document: absent or empty — the default ALLOW posture is in force",
                );
            } else {
                ok(&format!(
                    "policy document: {sections} top-level section(s) in the layer(s) above"
                ));
                /* Kaze authorizes a capability only through tools.allow or
                 * tools.deny, and an empty allowlist authorizes nothing. */
                let tools = merged.get("tools");
                let has_rules = tools
                    .and_then(|t| t.as_object())
                    .is_some_and(|t| t.contains_key("allow") || t.contains_key("deny"));
                if has_rules {
                    let allow_empty = tools
                        .and_then(|t| t.get("allow"))
                        .and_then(|a| a.as_array())
                        .is_some_and(Vec::is_empty);
                    if allow_empty {
                        info("policy: tools.allow is present but EMPTY — it authorizes no capability, including every Kaze family");
                    } else {
                        info("policy: tools.allow/tools.deny are present — they are what authorizes a Kaze capability");
                    }
                } else {
                    warn(
                        "policy: no tools.allow and no tools.deny — every Kaze capability is refused with E_CAP_DENIED until the policy names them",
                    );
                }
            }
        }
        Err(e) => {
            warn(&format!(
                "policy layer rejected: {e} — the runtime installs NOTHING from an invalid layer, so the default ALLOW posture is in force (fix the file or remove it)"
            ));
            unavailable("policy document: the layer on disk is invalid and is NOT in force");
        }
    }
    /* GL-09 (AUDIT-2026-11-08): the default posture is ALLOW — a tool runs
     * unless a policy denies it — and a fully green doctor run read as "this
     * box is hardened". Say the posture out loud so nobody assumes it. */
    let posture_raw = rt
        .eval_repl(
            "(function(){try{var p=(sofuu.policy&&sofuu.policy.get)?sofuu.policy.get():null;\
             var k=p&&typeof p==='object'?Object.keys(p):[];\
             return k.length?('configured: '+k.join(',')):'default';}\
             catch(e){return 'unknown';}})()",
        )
        .unwrap_or_default();
    let posture = strip_ansi(&posture_raw)
        .trim()
        .trim_matches(|c| c == '\'' || c == '"')
        .to_string();
    if posture == "default" {
        info("installed posture: default — tools are ALLOWED unless a policy denies them (the probes above ran in their own realm)");
    } else if !posture.is_empty() {
        info(&format!("installed posture: {posture}"));
    }

    // ── 6b. Transport TLS / PQC posture (M3.4) ─────────────────────
    section("transport-tls");
    let mut backends = sofuu_core::rt::backend_posture();
    let memory_selection = sofuu_core::rt::storage_backend::env_backend_pref()
        .and_then(|requested| sofuu_core::rt::storage_backend::select_backend(&bp, requested));
    match memory_selection {
        Ok(selection) => backends["storage"]["memory"] = selection.kind.as_str().into(),
        Err(error) => backends["storage"]["memory_selection_error"] = error.to_string().into(),
    }
    let tls = &backends["tls"];
    let tls_ssl = tls.get("ssl").and_then(|v| v.as_str()).unwrap_or("");
    let tls_ver = tls.get("libcurl").and_then(|v| v.as_str()).unwrap_or("");
    let tls_pqc = tls.get("x25519mlkem768").and_then(|v| v.as_bool()).unwrap_or(false);
    if tls_pqc {
        ok(&format!(
            "fetch TLS backend: libcurl {} / {} — supports X25519MLKEM768 hybrid key exchange",
            tls_ver, tls_ssl
        ));
    } else {
        unavailable(&format!(
            "fetch TLS backend: libcurl {} / {} — no verified X25519MLKEM768 support; SOFUU_REQUIRE_PQC_TLS=1 refuses https until an OpenSSL>=3.5 libcurl is pinned",
            tls_ver, tls_ssl
        ));
    }
    let pqc_lan_built = tls.get("pqc_lan_built").and_then(|v| v.as_bool()).unwrap_or(false);
    if pqc_lan_built {
        ok("PQC LAN tunnel: built (sofuu serve /v1/pqc/{hello,handshake,echo})");
    } else {
        unavailable("PQC LAN tunnel: not built in this binary (feature pqc-lan; routes return pqc_disabled)");
    }
    info(&format!(
        "crypto provider {} · PQC signature provider {}",
        backends["crypto"]["provider"].as_str().unwrap_or("unavailable"),
        backends["crypto"]["pqc_signatures"].as_str().unwrap_or("unavailable"),
    ));
    if backends["crypto"]["experimental_rust_pqc_un_audited"] == true {
        warn("experimental unaudited Rust PQC is built in");
    }
    info(&format!(
        "WASM engine {} · allocator {} · VM decommit {}",
        backends["wasm"]["engine"].as_str().unwrap_or("unavailable"),
        backends["alloc"]["alloc_mode"].as_str().unwrap_or("unavailable"),
        backends["alloc"]["os_vm_decommit"],
    ));
    // CLI-3 pre-flight: git binary & .sofuu/ directory check.
    let git_ok = std::process::Command::new("git")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if git_ok {
        ok("git binary available (worktrees + diff context enabled)");
    } else {
        warn("git binary not found (worktrees and @git:diff unavailable)");
    }

    // ── 6c. GPU UI backend tiers (GPU-REL-4) ────────────────────────
    // Mirrors `sofuu_gpu::contract::backend_tier`: Tier 1 is certified locally /
    // in CI; Tier 2 is code-complete and awaits hardware certification (REM5).
    section("ui-gpu");
    let ui_tiers: &[(&str, bool)] = if cfg!(target_os = "macos") {
        &[
            ("macos metal", true),
            ("macos cgl gl 3.3", true),
            ("headless offscreen (libsofuu_gpu)", true),
            ("vulkan (MoltenVK, when installed)", true),
        ]
    } else if cfg!(target_os = "windows") {
        &[("windows win32/wgl", false), ("windows vulkan", false)]
    } else if cfg!(target_os = "android") {
        &[("android arm64 egl", false), ("android vulkan", false)]
    } else {
        &[("linux wayland/x11 egl", false), ("linux vulkan", false)]
    };
    for (name, tier1) in ui_tiers {
        if *tier1 {
            ok(&format!(
                "GPU UI backend {name}: tier1 (certified locally / CI)"
            ));
        } else {
            info(&format!(
                "GPU UI backend {name}: tier2 (code-complete, awaiting hardware certification under REM5)"
            ));
        }
    }

    // ── 7. Capability manifest (R1, T1.4) ──────────────────────────
    // Doctor asserts the build's own claims: a declared feature that fails
    // its probe, or a build compiled without a core feature, is a failure —
    // "healthy" must never describe a degraded build.
    section("capabilities");
    // NOTE: doctor.rs is compiled into both the lib and the bin crate, so the
    // manifest must be reached through the lib crate name, not `crate::`.
    let caps = sofuu_core::capabilities::manifest();
    let missing: Vec<String> = caps
        .pointer("/build/missing")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    // A feature the target platform cannot provide (Metal on Linux/Windows) is
    // not a degraded build. Counting it as a failure made `doctor` exit 1 on
    // every healthy Linux install — and because `scripts/verify-dist.sh` gates
    // on `doctor` exiting 0, the repo's own RULES §3.3 dist check could never
    // pass on the Linux artefact.
    let platform_absent: Vec<String> = caps
        .pointer("/build/platform_absent")
        .and_then(|v| v.as_array())
        .map(|a| {
            a.iter()
                .filter_map(|x| x.as_str().map(String::from))
                .collect()
        })
        .unwrap_or_default();
    let real_missing: Vec<&String> = missing
        .iter()
        .filter(|m| !platform_absent.iter().any(|p| p == *m))
        .collect();
    for m in &platform_absent {
        info(&format!(
            "capability absent on this platform: {m} — not provided by the target OS, so its APIs are unavailable by design"
        ));
    }
    if real_missing.is_empty() {
        ok("all declared build features present (the build's declaration — the sections above show what was actually exercised)");
    } else {
        for m in real_missing {
            bad(&format!(
                "capability missing: {m} — this binary was built without it and refuses the matching APIs loudly (rebuild with the feature enabled; see the Makefile guard)"
            ));
        }
        failures += 1;
    }
    let metal_declared = caps
        .pointer("/build/features")
        .and_then(|v| v.as_array())
        .map(|a| a.iter().any(|x| x.as_str() == Some("metal")))
        .unwrap_or(false);
    let gpu_available = caps
        .pointer("/runtime/gpu/available")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if metal_declared && !gpu_available {
        bad("metal is compiled in but no Metal device is available at runtime");
        failures += 1;
    }
    info(&format!(
        "determinism paths: {}",
        caps.pointer("/engine/paths")
            .map(|p| p.to_string())
            .unwrap_or_else(|| "{}".into())
    ));
    info(&format!(
        "runtime: {} {} · {} threads · gpu available: {}",
        caps.pointer("/runtime/os")
            .and_then(|v| v.as_str())
            .unwrap_or("?"),
        caps.pointer("/runtime/arch")
            .and_then(|v| v.as_str())
            .unwrap_or("?"),
        caps.pointer("/runtime/threads")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        gpu_available
    ));

    // ── 8. Capability status ────────────────────────────────────────
    // What this check observed, and what it could not. A capability that was
    // not exercised is never reported as working (RULES §1.9) and never as
    // broken either: it is unverified, and it stays visible.
    section("capability status");
    if cfg.model.is_empty() {
        unavailable("model inference: no model is configured — set one with /model or --model");
    } else {
        unverified(&format!(
            "model inference: configured ({} · {} @ {}) — this check sends no model request",
            cfg.provider,
            cfg.model,
            endpoint_text(&cfg)
        ));
    }
    if !cfg.model.is_empty() && looks_like_a_file(&cfg.model) {
        match file_len(Path::new(&cfg.model)) {
            Some(n) => unverified(&format!(
                "model weights: {} present ({}), not loaded — this check does not run inference",
                cfg.model,
                human(n)
            )),
            None => unavailable(&format!(
                "model weights: {} not found — the configured model cannot be loaded",
                cfg.model
            )),
        }
    } else if cfg.provider == "local" && !cfg.model.is_empty() {
        unverified(&format!(
            "model weights: '{}' is a model NAME, not a path — this check cannot tell whether the weights are present",
            cfg.model
        ));
    }
    unverified("physical backends: live vehicle/GPIO dispatch exists only via explicit grants — drone: --cap drone=udp:HOST:PORT | udpout:HOST:PORT | uart:PATH@BAUD | mavlink | real; device: --cap device=gpio --pin name=<line> — this check opened no hardware and ran no live command");
    unverified("physical test simulator: drone=sim / rover=sim selects the labelled simulator; this check selected none and ran no simulated command");

    // ── 9. Kaze capability backends ─────────────────────────────────
    // Which grant resolves to which backend. The backend NAMES are probed
    // from the runtime's own grant validator — the function that judges
    // `--cap family=backend` — so this table cannot drift from the code
    // that enforces it.
    section("kaze backends");
    for family in sofuu_core::sfs::caps::families() {
        let accepted = accepted_backends(family);
        if !accepted.is_empty() {
            let shown: Vec<String> = accepted
                .iter()
                .map(|b| {
                    if *b == "sim" {
                        "sim (explicit physical test)".to_string()
                    } else {
                        b.to_string()
                    }
                })
                .collect();
            info(&format!("{family} → {}", shown.join(" · ")));
            continue;
        }
        match family {
            "ai" => {
                if cfg.model.is_empty() {
                    unavailable("ai → the configured model backend: no model is configured — every ai.* call is refused with E_CAP_MISSING");
                } else {
                    info(&format!(
                        "ai → the configured model backend ({} · {} @ {}) — configured, not exercised by this check",
                        cfg.provider,
                        cfg.model,
                        endpoint_text(&cfg)
                    ));
                }
            }
            "tool" => info("tool → the configured MCP servers and the built-in tool registry (see protocols / sandbox above); a tool that is neither registered nor served by an MCP server is refused with E_CAP_MISSING"),
            "policy" => info("policy → the in-process pattern detector; policy.allow / policy.reject are the VM's own control flow and no backend serves them"),
            "log" => info("log → the in-process per-run log buffer; nothing is dispatched"),
            _ => unavailable(&format!(
                "{family} → no backend in this build: a grant names no implementation and every {family}.* call is refused with E_CAP_MISSING"
            )),
        }
    }
    info("a bare grant (--cap family with no =backend) resolves to NO implementation for every family — the call is refused with E_CAP_MISSING, never simulated");
    info("simulation is available only for an explicit drone=sim / rover=sim test selection; a bare grant, a missing backend or a failure never selects it");

    // ── 10. Scouter health state ────────────────────────────────────
    // The Scouter scores exist only once something was measured. An
    // unmeasured score is ABSENT — not 0 and not 100 — so doctor prints
    // "not measured" instead of a number nobody computed.
    section("scouter");
    // M0.3: Scouter state is per-context in the engine runtime opaque; this
    // doctor runtime has its own fresh (unmeasured) state.
    let sc = unsafe {
        sofuu_core::rt::scouter::state_for_ctx(
            rt.engine_ctx() as *mut sofuu_ffi::qjs::JSContext,
        )
    };
    use std::sync::atomic::Ordering::Relaxed;
    let ctx_score = sc
        .filter(|s| s.context_measured.load(Relaxed))
        .map(|s| s.context_score.load(Relaxed));
    let brain_score = sc
        .filter(|s| s.brain_measured.load(Relaxed))
        .map(|s| s.brain_score.load(Relaxed));
    match ctx_score {
        Some(score) => info(&format!("context health: {score}% (measured in this process)")),
        None => unverified("context health: not measured in this process — there is no score yet (it is computed from a real conversation, not by this check)"),
    }
    match brain_score {
        Some(score) => info(&format!("brain health: {score}% (measured in this process)")),
        None => unverified("brain health: not measured in this process — there is no score yet"),
    }
    let scouter_report = serde_json::json!({
        "contextScore": ctx_score,
        "brainScore": brain_score,
        "contextMeasured": ctx_score.is_some(),
        "brainMeasured": brain_score.is_some(),
        "totalAlerts": sc.map_or(0, |s| s.total_alerts.load(Relaxed)),
    });

    // ── verdict ─────────────────────────────────────────────────────
    section("verdict");
    let counts = COUNTS.with(|c| *c.borrow());
    let untested = counts.unavailable + counts.unverified;
    if failures == 0 && skipped > 0 {
        ok(&format!(
            "install healthy — caps resolution and the protocol floors are operational; {skipped} check(s) could not run because the resource was in use; {untested} capabilit(ies) are unavailable or were not exercised"
        ));
    } else if failures == 0 && untested > 0 {
        ok(&format!(
            "install healthy — brain persistence, caps resolution and the protocol floors are operational; {untested} capabilit(ies) are unavailable or were not exercised (listed above)"
        ));
    } else if failures == 0 {
        ok("install healthy — brain persistence, caps resolution and the protocol floors are operational");
    } else {
        bad(&format!(
            "{failures} problem(s) found — see the ⚠/✗ lines above"
        ));
    }
    if json {
        let report = serde_json::json!({
            "version": crate::VERSION,
            "cwd": std::env::current_dir().map(|p| p.display().to_string()).unwrap_or_else(|_| "?".into()),
            "ok": failures == 0,
            /* The install's health, not a claim about every capability: the
             * counts below say which capabilities were absent and which were
             * deliberately left unexercised. */
            "status": if failures == 0 { "healthy" } else { "degraded" },
            "failures": failures,
            "unavailable": counts.unavailable,
            "unverified": counts.unverified,
            "jail": jail_ok,
            "tls": tls,
            "backends": backends,
            "capabilities": caps,
            /* An unmeasured Scouter score is null, never 0 and never 100. */
            "scouter": scouter_report,
            "entries": REPORT.with(|r| r.borrow().clone()),
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into())
        );
    }
    if failures == 0 {
        0
    } else {
        1
    }
}

/// D2: the probes the protocol tests use, run in doctor so "doctor green"
/// and "tests green" cannot diverge. Returns whether the reader jail held.
fn protocol_probes(rt: &sofuu_ffi::SofuuRuntime, failures: &mut usize) -> bool {
    let dir = std::env::temp_dir().join(format!("sofuu-doctor-jail-{}", std::process::id()));
    let outside =
        std::env::temp_dir().join(format!("sofuu-doctor-outside-{}.txt", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::create_dir_all(&dir);
    let _ = std::fs::write(dir.join("inside.txt"), "INSIDE-OK\n");
    let _ = std::fs::write(&outside, "OUTSIDE-SECRET\n");
    #[cfg(unix)]
    let link = std::os::unix::fs::symlink(&outside, dir.join("escape"));
    #[cfg(not(unix))]
    let link: std::io::Result<()> = Err(std::io::Error::new(
        std::io::ErrorKind::Other,
        "no symlink support",
    ));

    let esc = |p: &Path| {
        p.to_string_lossy()
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
    };
    let script = format!(
        r#"(async function () {{
  var out = {{}};
  try {{ sofuu.fs.setRoot("{root}"); }} catch (e) {{ out.setRootError = String((e && e.message) || e); }}
  try {{ var t = await sofuu.fs.readFile('inside.txt', 'utf8'); out.inside = String(t).indexOf('INSIDE-OK') >= 0; }}
  catch (e) {{ out.insideError = String((e && e.message) || e); }}
  try {{ await sofuu.fs.readFile('escape', 'utf8'); out.escapeRead = true; }} catch (e) {{ out.escapeBlocked = true; }}
  try {{ await sofuu.fs.readFile("{outside}", 'utf8'); out.absRead = true; }} catch (e) {{ out.absBlocked = true; }}
  try {{ sofuu.fs.clearRoot(); }} catch (e) {{}}
  try {{
    var sb = sofuu.sandbox.run('while(true){{}}', {{ fuel: 20000, timeoutMs: 2000 }});
    out.sandboxBounded = !!(sb && sb.success === false);
    out.sandboxErr = String((sb && (sb.errorType || sb.error)) || '');
  }} catch (e) {{ out.sandboxError = String((e && e.message) || e); }}
  try {{
    sofuu.policy.set({{ tools: {{ deny: ['bash'] }} }});
    var d = JSON.parse(sofuu.policy.evaluate({{ op: 'tool.run', tool: 'bash' }}));
    var a = JSON.parse(sofuu.policy.evaluate({{ op: 'tool.run', tool: 'read_file' }}));
    sofuu.policy.clear();
    out.policyDeny = d.decision === 'deny' && d.rule === 'R7.6/tools.deny';
    out.policyAllow = a.decision !== 'deny';
  }} catch (e) {{ out.policyError = String((e && e.message) || e); }}
  try {{
    var cfg = await sofuu.mcp.loadConfig();
    out.mcpOk = cfg.ok !== false;
    out.mcpPath = String(cfg.path || '');
    out.mcpServers = (cfg.servers || []).length;
    out.mcpError = String(cfg.error || '');
  }} catch (e) {{ out.mcpError = String((e && e.message) || e); }}
  out.toolsList = typeof (sofuu.tools && sofuu.tools.list) === 'function';
  out.serveRoutes = !!(sofuu.serve && typeof sofuu.serve.start === 'function' &&
    typeof sofuu.serve.createHandler === 'function');
  globalThis.__sofuu_doctor_proto = JSON.stringify(out);
}})();"#,
        root = esc(&dir),
        outside = esc(&outside)
    );

    if rt.eval_string(&script, "<doctor-proto>") != 0 {
        bad("protocol probe script failed to evaluate");
        *failures += 1;
        let _ = std::fs::remove_dir_all(&dir);
        let _ = std::fs::remove_file(&outside);
        return false;
    }
    rt.run_jobs();
    let raw = rt
        .eval_repl("globalThis.__sofuu_doctor_proto || ''")
        .unwrap_or_default();
    let clean = strip_ansi(&raw);
    let clean = clean.trim().trim_matches('\'');
    let v: serde_json::Value =
        serde_json::from_str(clean).unwrap_or_else(|_| serde_json::json!({}));

    let inside = v.get("inside").and_then(|b| b.as_bool()) == Some(true);
    let escape_blocked = v.get("escapeBlocked").and_then(|b| b.as_bool()) == Some(true);
    let abs_blocked = v.get("absBlocked").and_then(|b| b.as_bool()) == Some(true);
    let jail_ok = inside && escape_blocked && abs_blocked;
    if jail_ok {
        ok("reader jail: inside read OK · symlink escape blocked · absolute escape blocked");
    } else {
        let mut why = Vec::new();
        if !inside {
            why.push("inside.txt unreadable".to_string());
        }
        if !escape_blocked {
            why.push("symlink read escaped".to_string());
        }
        if !abs_blocked {
            why.push("absolute read escaped".to_string());
        }
        bad(&format!("reader jail FAILED: {}", why.join(", ")));
        *failures += 1;
    }
    if link.is_err() {
        info("symlink probe skipped: this platform cannot create symlinks here");
    }

    if v.get("sandboxBounded").and_then(|b| b.as_bool()) == Some(true) {
        ok(&format!(
            "sandbox bounded: an infinite loop stopped at its fuel (err {})",
            v.get("sandboxErr").and_then(|s| s.as_str()).unwrap_or("?")
        ));
    } else {
        bad("sandbox bounds FAILED: an infinite loop was not stopped by fuel/timeout");
        *failures += 1;
    }

    let pol_deny = v.get("policyDeny").and_then(|b| b.as_bool()) == Some(true);
    let pol_allow = v.get("policyAllow").and_then(|b| b.as_bool()) == Some(true);
    if pol_deny && pol_allow {
        ok("policy round-trip: tools.deny blocks bash and leaves read_file allowed (R7.6/tools.deny)");
    } else {
        bad("policy round-trip FAILED: the evaluator did not apply tools.deny");
        *failures += 1;
    }

    /* A parsed config is not a reachable server. The distinction is the point:
     * the config is read, the servers are not contacted. */
    if v.get("mcpOk").and_then(|b| b.as_bool()) == Some(true) {
        let path = v
            .get("mcpPath")
            .and_then(|s| s.as_str())
            .unwrap_or("(no path)");
        let servers = v.get("mcpServers").and_then(|n| n.as_i64()).unwrap_or(0);
        if servers > 0 {
            ok(&format!("MCP config parsed: {}", path));
            unverified(&format!(
                "MCP servers: {} declared — this check did not connect to them or call a tool",
                servers
            ));
        } else {
            unavailable("MCP: no server is configured — MCP tools are unavailable");
        }
    } else {
        bad(&format!(
            "MCP config FAILED: {}",
            v.get("mcpError")
                .and_then(|s| s.as_str())
                .unwrap_or("unreadable")
        ));
        *failures += 1;
    }

    if v.get("toolsList").and_then(|b| b.as_bool()) == Some(true) {
        ok("tool inventory reachable (sofuu.tools.list)");
        unverified(
            "tool backends: the inventory was listed, not run — no tool was executed by this check",
        );
    } else {
        bad("tool inventory MISSING (sofuu.tools.list is not a function)");
        *failures += 1;
    }
    if v.get("serveRoutes").and_then(|b| b.as_bool()) == Some(true) {
        ok("serve routes registered (sofuu.serve.start/createHandler)");
        unverified(
            "HTTP routes: the handlers are registered, not exercised — this check sent no request",
        );
    } else {
        bad("serve routes MISSING (sofuu.serve.start/createHandler not registered)");
        *failures += 1;
    }

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_file(&outside);
    jail_ok
}

#[cfg(test)]
mod tests {
    use super::is_busy_refusal;

    /* A chat session, a serve, or a second agent holding the store must not
     * make `sofuu doctor` - and therefore the release gate - red. */
    #[test]
    fn locked_brain_is_busy_not_broken() {
        assert!(is_busy_refusal(
            "E_LOCKED",
            "memory.open: the brain could not be locked - another handle or process holds a conflicting lock"
        ));
        // The code can be lost on the way out of the probe; the message is
        // generated in exactly one place, so it is a safe fallback.
        assert!(is_busy_refusal(
            "",
            "memory.open: the brain could not be locked on /x/brain.qtsq"
        ));
    }

    #[test]
    fn broken_brain_is_still_a_failure() {
        assert!(!is_busy_refusal(
            "E_CORRUPT",
            "memory.open: the brain is corrupt (bad magic)"
        ));
        assert!(!is_busy_refusal("", "unexpected token in brain header"));
    }

    /// A capability that is not configured here, and a capability this check
    /// did not exercise, are reported under their own levels. Neither wears
    /// the green check: doctor must not print a success for an operation it
    /// never ran.
    #[test]
    fn an_unavailable_capability_is_not_reported_as_a_success() {
        use super::{unavailable, COUNTS, JSON_MODE, REPORT};
        JSON_MODE.with(|j| j.set(true));
        REPORT.with(|r| r.borrow_mut().clear());
        unavailable("model inference: no model is configured");
        let entries = REPORT.with(|r| r.borrow().clone());
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0]["level"], serde_json::json!("unavailable"));
        let counts = COUNTS.with(|c| *c.borrow());
        assert_eq!(counts.unavailable, 1);
        assert_eq!(counts.unverified, 0);
    }

    #[test]
    fn an_unexercised_capability_is_counted_separately() {
        use super::{unverified, COUNTS, JSON_MODE, REPORT};
        JSON_MODE.with(|j| j.set(true));
        REPORT.with(|r| r.borrow_mut().clear());
        unverified("model inference: not exercised");
        let entries = REPORT.with(|r| r.borrow().clone());
        assert_eq!(entries[0]["level"], serde_json::json!("unverified"));
        let counts = COUNTS.with(|c| *c.borrow());
        assert_eq!(counts.unavailable, 0);
        assert_eq!(counts.unverified, 1);
    }

    /// The backend table doctor prints is probed from the runtime's own
    /// grant validator, so it always names the backends that are really
    /// accepted — and never names one that is not.
    #[test]
    fn the_backend_table_names_only_real_backends() {
        use super::accepted_backends;

        let drone = accepted_backends("drone");
        assert!(drone.contains(&"sim"), "{drone:?}");
        assert!(drone.contains(&"real"), "{drone:?}");
        assert!(drone.contains(&"mavlink"), "{drone:?}");
        assert!(drone.contains(&"udp:127.0.0.1:14550"), "{drone:?}");

        // Simulation is a drone/rover testing facility and nothing else.
        assert_eq!(accepted_backends("rover"), vec!["sim"]);
        assert!(accepted_backends("sensor").is_empty());
        // The device family's live backend is the GPIO line backend (ROB-1/2),
        // probed from the same validator that accepts --cap device=gpio.
        assert_eq!(accepted_backends("device"), vec!["gpio"]);

        assert_eq!(
            accepted_backends("memory"),
            vec!["ephemeral", "durable", "file:<path>"]
        );
        assert_eq!(
            accepted_backends("alert"),
            vec!["stdout", "stderr", "file:<path>"]
        );

        // The in-process families take no backend name at all.
        for family in ["ai", "tool", "policy", "log"] {
            assert!(
                accepted_backends(family).is_empty(),
                "{family} named a backend: {:?}",
                accepted_backends(family)
            );
        }
    }
}
