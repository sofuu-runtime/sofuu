//! sofuu-web compile --web <dir> -o <out> [--embed-brain <path>]
//!
//! AOT web build:
//!   1. static build (build::run_build) -- HTML pages + public assets;
//!   2. the SSR module graph for every page route is compiled to QuickJS
//!      bytecode under <out>/_sofuu/aot/modules/*.bc with a manifest;
//!   3. a standalone launcher (<out>/sofuu-web-server) is produced by
//!      appending the whole output tree as a payload to a copy of this
//!      executable. Running it extracts the payload and serves page routes by
//!      evaluating the AOT bytecode manifest (crate::aot), with the normal
//!      preview handler as fallback for everything else.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::api;
use crate::build::{self, BuildOptions};
use crate::config::LoadedConfig;
use crate::preview::{self, PreviewOptions};
use crate::qjs::{self, Qjs};
use crate::router;
use crate::ssr;

const LAUNCHER_NAME: &str = "sofuu-web-server";

const HELP: &str = "sofuu-web compile -- AOT web build (bytecode server + standalone launcher)

USAGE:
  sofuu-web compile --web <dir> -o <out> [--embed-brain <path>]

OPTIONS
  --web                   Build the web target (required by this CLI)
  -o, --out <dir>         Output directory (default: <dir>/dist-aot)
      --embed-brain <p>   Carry a .qtsq brain into the output
  -p, --port <port>       Port used when running the generated launcher
      --host <host>       Host used when running the generated launcher

OUTPUT
  <out>/...               static pages and assets (same layout as build)
  <out>/_sofuu/aot/       QuickJS module bytecode (*.bc) + manifest.json
  <out>/sofuu-web-server  standalone launcher: run it and open its URL
";

fn hash_name(s: &str) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    format!("{:016x}", h.finish())
}

pub fn run(args: &[String]) -> i32 {
    let mut root: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut brain: Option<PathBuf> = None;
    let mut i = 0usize;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--web" => {}
            "-h" | "--help" => {
                print!("{}", HELP);
                return 0;
            }
            "-o" | "--out" => {
                i += 1;
                match args.get(i) {
                    Some(v) => out = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("sofuu-web: missing value for {}", a);
                        return 2;
                    }
                }
            }
            "--embed-brain" => {
                i += 1;
                match args.get(i) {
                    Some(v) => brain = Some(PathBuf::from(v)),
                    None => {
                        eprintln!("sofuu-web: missing value for --embed-brain");
                        return 2;
                    }
                }
            }
            "-p" | "--port" | "--host" => {
                // Accepted for parity with the generated launcher invocation;
                // ignored by the compiler itself.
                i += 1;
            }
            other if other.starts_with('-') => {
                eprintln!("sofuu-web compile: unknown option: {}", other);
                eprintln!("Run sofuu-web compile --help for usage.");
                return 2;
            }
            other => {
                if root.is_some() {
                    eprintln!("sofuu-web compile: unexpected extra argument: {}", other);
                    return 2;
                }
                root = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }
    let root = match root {
        Some(r) => r,
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let out = out.unwrap_or_else(|| root.join("dist-aot"));
    match compile_web(&root, &out, brain.as_deref()) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("sofuu-web compile failed: {}", e);
            1
        }
    }
}

fn compile_web(root: &Path, out: &Path, brain: Option<&Path>) -> Result<(), String> {
    let report = build::run_build(&BuildOptions {
        root: root.to_path_buf(),
        out: Some(out.to_path_buf()),
    })?;
    let out_dir = report.out_dir.clone();
    if let Some(b) = brain {
        let aot_dir = out_dir.join("_sofuu").join("aot");
        fs::create_dir_all(&aot_dir)
            .map_err(|e| format!("cannot create {}: {}", aot_dir.display(), e))?;
        let dest = aot_dir.join("brain.qtsq");
        fs::copy(b, &dest)
            .map_err(|e| format!("cannot copy --embed-brain {}: {}", b.display(), e))?;
        // A segmented .qtsq store keeps its segments in the sibling
        // `<path>.d/` directory; carry the whole store, not just the manifest.
        let seg_dir = PathBuf::from(format!("{}.d", b.display()));
        if seg_dir.is_dir() {
            let dest_seg = PathBuf::from(format!("{}.d", dest.display()));
            copy_dir_recursive(&seg_dir, &dest_seg)?;
        }
    }
    let (pages, modules, bytes) = aot_compile(&out_dir, root)?;
    let launcher = install_launcher(&out_dir)?;
    println!("Sofuu web AOT compile complete:");
    println!("  out:      {}", out_dir.display());
    println!("  pages:    {} static page(s)", report.pages);
    println!(
        "  bytecode: {} page route(s), {} module(s), {} bytes",
        pages, modules, bytes
    );
    println!("  launcher: {}", launcher.display());
    println!("Run: {} --port 3000", launcher.display());
    Ok(())
}

/// Compile the SSR module graph of every page route to QuickJS bytecode.
/// Returns (page routes, module count, total bytecode bytes).
fn aot_compile(out_dir: &Path, root: &Path) -> Result<(usize, usize, usize), String> {
    let cfg = LoadedConfig::load(root);
    let routes = router::scan_routes(&cfg);
    let mut map: BTreeMap<String, String> = BTreeMap::new();
    // (pattern, entry_url, ssr, stream)
    let mut page_entries: Vec<(String, String, bool, bool)> = Vec::new();
    for page in &routes.pages {
        let eu = ssr::entry_url(page);
        let m = ssr::build_module_map(&cfg, &routes, &eu)
            .map_err(|e| format!("{}: {}", page.pattern, e))?;
        let stream = m
            .iter()
            .any(|(url, src)| !url.starts_with("/_sofuu/") && src.contains("Suspense"));
        for (k, v) in m {
            map.entry(k).or_insert(v);
        }
        page_entries.push((
            page.pattern.clone(),
            eu,
            !router::route_ssr_disabled(&cfg, page),
            stream,
        ));
    }

    // API routes: compile the API bootstrap + each handler graph to bytecode.
    let mut api_entries: Vec<Value> = Vec::new();
    for a in &routes.apis {
        let m = api::build_api_module_map(&cfg, &routes, &a.module)
            .map_err(|e| format!("api {}: {}", a.pattern, e))?;
        for (k, v) in m {
            map.entry(k).or_insert(v);
        }
        api_entries.push(json!({
            "pattern": a.pattern,
            "module": a.module,
            "methods": a.methods,
            "origin": a.origin,
            "pages_style": a.pages_style,
        }));
    }

    // Server actions: every "use server" export plus its module graph.
    let mut action_entries: Vec<Value> = Vec::new();
    let mut action_modules: std::collections::HashSet<String> = std::collections::HashSet::new();
    for a in router::scan_actions(&cfg) {
        if action_modules.insert(a.module.clone()) {
            let m = api::build_api_module_map(&cfg, &routes, &a.module)
                .map_err(|e| format!("action {}: {}", a.id, e))?;
            for (k, v) in m {
                map.entry(k).or_insert(v);
            }
        }
        action_entries.push(json!({
            "id": a.id,
            "module": a.module,
            "export": a.export,
        }));
    }

    // Project middleware (same api/bootstrap path, middleware:true).
    let mut middleware_entry: Option<String> = None;
    if let Some(mw) = &routes.middleware {
        let m = api::build_api_module_map(&cfg, &routes, mw)
            .map_err(|e| format!("middleware: {}", e))?;
        for (k, v) in m {
            map.entry(k).or_insert(v);
        }
        middleware_entry = Some(mw.clone());
    }

    // Policy document baked into the manifest so the standalone server runs
    // with the same R7 floor as dev (fail closed at compile time if invalid).
    let policy_doc: Option<Value> = match cfg.policy_file_path() {
        Some(p) => {
            let raw = fs::read_to_string(&p)
                .map_err(|e| format!("sofuu.web.json policyFile {}: {}", p.display(), e))?;
            let doc: Value = serde_json::from_str(&raw)
                .map_err(|e| format!("sofuu.web.json policyFile {}: {}", p.display(), e))?;
            sofuu_core::rt::policy::validate_policy_document(&doc)
                .map_err(|e| format!("sofuu.web.json policyFile {}: {}", p.display(), e))?;
            Some(doc)
        }
        None => None,
    };

    let aot_dir = out_dir.join("_sofuu").join("aot");
    let mod_dir = aot_dir.join("modules");
    fs::create_dir_all(&mod_dir)
        .map_err(|e| format!("cannot create {}: {}", mod_dir.display(), e))?;
    let mut modules_manifest = serde_json::Map::new();
    let mut total = 0usize;
    let mut failures: Vec<String> = Vec::new();
    if !map.is_empty() {
        let hm: std::collections::HashMap<String, String> =
            map.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        qjs::install_modules(hm);
        let mut engine = Qjs::new();
        for (url, src) in &map {
            match engine.compile_module_bc(src, url) {
                Ok(bc) => {
                    let rel = format!("modules/{}.bc", hash_name(url));
                    fs::write(aot_dir.join(&rel), &bc)
                        .map_err(|e| format!("cannot write {}: {}", rel, e))?;
                    total += bc.len();
                    modules_manifest.insert(url.clone(), Value::String(rel));
                }
                Err(e) => failures.push(format!("{}: {}", url, e)),
            }
        }
        drop(engine);
        qjs::clear_modules();
    }
    if !failures.is_empty() {
        return Err(format!(
            "AOT bytecode compilation failed for {} module(s): {}",
            failures.len(),
            failures.join("; ")
        ));
    }
    let brain_rel = if aot_dir.join("brain.qtsq").exists() {
        Some("brain.qtsq")
    } else {
        None
    };
    let pages_json: Vec<Value> = page_entries
        .iter()
        .map(|(pattern, eu, ssr, stream)| {
            json!({
                "pattern": pattern,
                "entry": eu,
                "bytecode": modules_manifest.get(eu).cloned().unwrap_or(Value::Null),
                "ssr": ssr,
                "stream": stream,
            })
        })
        .collect();
    let manifest = json!({
        "format": "sofuu-web-aot/1",
        "generator": "sofuu-web compile --web",
        "title": cfg.title,
        "pages": pages_json,
        "apis": api_entries,
        "actions": action_entries,
        "middleware": middleware_entry,
        "policy": policy_doc,
        "modules": modules_manifest,
        "module_count": map.len(),
        "bytecode_bytes": total,
        "brain": brain_rel,
    });
    let text = serde_json::to_string_pretty(&manifest).map_err(|e| e.to_string())?;
    fs::write(aot_dir.join("manifest.json"), text)
        .map_err(|e| format!("cannot write AOT manifest: {}", e))?;
    Ok((page_entries.len(), map.len(), total))
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("cannot create {}: {}", dst.display(), e))?;
    let entries = fs::read_dir(src).map_err(|e| format!("cannot read {}: {}", src.display(), e))?;
    for entry in entries.flatten() {
        let p = entry.path();
        let target = dst.join(entry.file_name());
        if p.is_dir() {
            copy_dir_recursive(&p, &target)?;
        } else if p.is_file() {
            fs::copy(&p, &target)
                .map_err(|e| format!("cannot copy {}: {}", p.display(), e))?;
        }
    }
    Ok(())
}

fn collect_files(dir: &Path) -> Vec<(String, Vec<u8>)> {
    fn walk(base: &Path, dir: &Path, out: &mut Vec<(String, Vec<u8>)>) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                walk(base, &p, out);
            } else if ft.is_file() {
                let Ok(rel) = p.strip_prefix(base) else {
                    continue;
                };
                let rel = rel.to_string_lossy().replace('\\', "/");
                if rel == LAUNCHER_NAME {
                    continue;
                }
                if let Ok(data) = fs::read(&p) {
                    out.push((rel, data));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(dir, dir, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn encode_archive(files: &[(String, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for (path, data) in files {
        out.extend_from_slice(&(path.len() as u32).to_le_bytes());
        out.extend_from_slice(path.as_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

fn is_safe_archive_path(rel: &str) -> bool {
    if rel.is_empty() || rel.contains('\0') || rel.contains('\\') {
        return false;
    }
    let mut saw_normal = false;
    for comp in Path::new(rel).components() {
        match comp {
            std::path::Component::Normal(_) => saw_normal = true,
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir
            | std::path::Component::RootDir
            | std::path::Component::Prefix(_) => return false,
        }
    }
    saw_normal
}

fn decode_archive(buf: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    let mut at = 0usize;
    let end = at.checked_add(4)?;
    let n = u32::from_le_bytes(buf.get(at..end)?.try_into().ok()?) as usize;
    at = end;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let end = at.checked_add(4)?;
        let plen = u32::from_le_bytes(buf.get(at..end)?.try_into().ok()?) as usize;
        at = end;
        let end = at.checked_add(plen)?;
        let path = String::from_utf8(buf.get(at..end)?.to_vec()).ok()?;
        if !is_safe_archive_path(&path) {
            return None;
        }
        at = end;
        let end = at.checked_add(4)?;
        let dlen = u32::from_le_bytes(buf.get(at..end)?.try_into().ok()?) as usize;
        at = end;
        let end = at.checked_add(dlen)?;
        let data = buf.get(at..end)?.to_vec();
        at = end;
        out.push((path, data));
    }
    Some(out)
}

fn install_launcher(out_dir: &Path) -> Result<PathBuf, String> {
    let exe =
        std::env::current_exe().map_err(|e| format!("cannot locate current executable: {}", e))?;
    let files = collect_files(out_dir);
    let archive = encode_archive(&files);
    let dest = out_dir.join(LAUNCHER_NAME);
    let _ = fs::remove_file(&dest);
    fs::copy(&exe, &dest).map_err(|e| format!("cannot copy launcher: {}", e))?;
    #[cfg(target_os = "macos")]
    {
        // A linker-signed Mach-O cannot be extended in place: `codesign -f`
        // rejects it with "main executable failed strict validation". Strip
        // the signature first (this truncates the old signature blob), then
        // append the payload and re-sign, extending __LINKEDIT so the
        // signature covers the new bytes.
        let _ = std::process::Command::new("codesign")
            .args(["--remove-signature"])
            .arg(&dest)
            .output();
    }
    let mut data = fs::read(&dest).map_err(|e| e.to_string())?;
    append_web_trailer(&mut data, &archive)?;
    let macho = extend_linkedit_data(&mut data)?;
    fs::write(&dest, &data).map_err(|e| e.to_string())?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        let _ = macho;
        sign_adhoc(&dest)?;
    }
    #[cfg(not(target_os = "macos"))]
    {
        // ELF/PE executables tolerate trailing payload bytes; there is no
        // platform signature covering them, so nothing else is required here.
        let _ = macho;
    }
    Ok(dest)
}

/// Append the checksummed `SFUUWEB2` trailer:
/// `[archive][archive_len u64][sha256 32][SFUUWEB2]`.
fn append_web_trailer(data: &mut Vec<u8>, archive: &[u8]) -> Result<(), String> {
    let hex = sofuu_core::compiler_strict::sha256_hex(archive);
    let digest = sofuu_core::rt::digest::unhex(&hex)
        .filter(|d| d.len() == 32)
        .ok_or_else(|| "sofuu-web compile: could not hash the launcher archive".to_string())?;
    data.extend_from_slice(archive);
    data.extend_from_slice(&(archive.len() as u64).to_le_bytes());
    data.extend_from_slice(&digest);
    data.extend_from_slice(sofuu_core::compiler::WEB_MAGIC_V2);
    Ok(())
}

/// Grow the __LINKEDIT segment's `filesize` to cover the appended payload so
/// that codesign can produce a valid ad-hoc signature for the whole file.
/// Pure byte transformation: returns false (no change) when `data` is not a
/// 64-bit Mach-O (ELF/PE launchers keep their trailing payload as-is).
fn extend_linkedit_data(data: &mut Vec<u8>) -> Result<bool, String> {
    fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
        let s = b.get(at..at + 4).ok_or("truncated Mach-O")?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64_at(b: &[u8], at: usize) -> Result<u64, String> {
        let s = b.get(at..at + 8).ok_or("truncated Mach-O")?;
        Ok(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }
    if data.len() < 32 || u32_at(data, 0)? != 0xfeed_facf {
        return Ok(false); // not a 64-bit Mach-O; leave it alone
    }
    let ncmds = u32_at(data, 16)? as usize;
    let mut off = 32usize;
    for _ in 0..ncmds {
        let cmd = u32_at(data, off)?;
        let cmdsize = u32_at(data, off + 4)? as usize;
        if cmdsize < 8 {
            break;
        }
        if cmd == 0x19 && data.len() >= off + 72 {
            let name = &data[off + 8..off + 24];
            if name.starts_with(b"__LINKEDIT") {
                let old_vmsize = u64_at(data, off + 32)?;
                let fileoff = u64_at(data, off + 40)?;
                let newsize = (data.len() as u64).saturating_sub(fileoff);
                if newsize == 0 {
                    return Err(
                        "sofuu-web compile: appended payload smaller than __LINKEDIT".into(),
                    );
                }
                data[off + 48..off + 56].copy_from_slice(&newsize.to_le_bytes());
                if newsize > old_vmsize {
                    let aligned = (newsize + 0x3fff) & !0x3fff;
                    data[off + 32..off + 40].copy_from_slice(&aligned.to_le_bytes());
                }
                return Ok(true);
            }
        }
        off += cmdsize;
    }
    Err("sofuu-web compile: no __LINKEDIT segment in the launcher".into())
}

#[cfg(target_os = "macos")]
fn sign_adhoc(path: &Path) -> Result<(), String> {
    let out = std::process::Command::new("codesign")
        .args(["-s", "-", "-f"])
        .arg(path)
        .output()
        .map_err(|e| format!("cannot run codesign: {}", e))?;
    if !out.status.success() {
        return Err(format!(
            "codesign failed on {}: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    Ok(())
}

/// Find and verify the payload trailer in a launcher file (tolerates the
/// codesign blob macOS appends after the trailer). SFUUWEB2 is always
/// checksum-verified; `SOFUU_AOT_VERIFY=1` also refuses legacy SFUUWEB1.
fn read_payload(exe: &Path) -> Result<Option<Vec<u8>>, String> {
    let bytes = fs::read(exe).map_err(|e| format!("cannot read launcher: {e}"))?;
    let require_v2 = matches!(
        std::env::var("SOFUU_AOT_VERIFY").ok().as_deref(),
        Some("1") | Some("true") | Some("yes")
    );
    let info = sofuu_core::compiler::web_embedded_payload(&bytes, require_v2)?;
    Ok(info.map(|i| i.payload))
}

/// Removes the extracted temp directory when the server returns (normal exit,
/// error, or SIGINT/SIGTERM-driven loop break).
struct ExtractGuard {
    dir: PathBuf,
}

impl Drop for ExtractGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Called at the top of main: if this executable carries an AOT payload,
/// extract it and serve page routes from its bytecode manifest (crate::aot),
/// with the preview server as the fallback.
pub fn try_serve_embedded() -> Option<i32> {
    let exe = std::env::current_exe().ok()?;
    let payload = match read_payload(&exe) {
        Ok(Some(p)) => p,
        Ok(None) => return None,
        Err(e) => {
            eprintln!("sofuu-web-server: {}", e);
            return Some(1);
        }
    };
    let files = match decode_archive(&payload) {
        Some(f) => f,
        None => {
            eprintln!("sofuu-web-server: embedded payload is corrupted");
            return Some(1);
        }
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut port: Option<u16> = None;
    let mut host = String::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("sofuu-web-server -- serve this standalone AOT web build");
                println!("Usage: sofuu-web-server [--port <port>] [--host <host>]");
                return Some(0);
            }
            "-p" | "--port" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    if let Ok(p) = v.parse::<u16>() {
                        port = Some(p);
                    }
                }
            }
            "--host" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    host = v.clone();
                }
            }
            _ => {}
        }
        i += 1;
    }
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    // Install the SIGINT/SIGTERM handler before extraction so a signal that
    // arrives during startup still runs the ExtractGuard cleanup.
    crate::aot::install_stop_handler();
    let dir = std::env::temp_dir().join(format!("sofuu-web-aot-{}-{}", std::process::id(), stamp));
    let _extract_guard = ExtractGuard { dir: dir.clone() };
    for (rel, data) in &files {
        if crate::aot::stopping() {
            return Some(0);
        }
        if !is_safe_archive_path(rel) {
            eprintln!("sofuu-web-server: refusing unsafe archive path: {}", rel);
            return Some(1);
        }
        let dest = dir.join(rel);
        if !dest.starts_with(&dir) {
            eprintln!("sofuu-web-server: refusing archive path outside target dir: {}", rel);
            return Some(1);
        }
        if let Some(parent) = dest.parent() {
            if let Err(e) = fs::create_dir_all(parent) {
                eprintln!("sofuu-web-server: cannot extract: {}", e);
                return Some(1);
            }
        }
        if let Err(e) = fs::write(&dest, data) {
            eprintln!("sofuu-web-server: cannot write {}: {}", dest.display(), e);
            return Some(1);
        }
    }
    eprintln!(
        "sofuu-web-server: extracted {} file(s) to {}",
        files.len(),
        dir.display()
    );
    if crate::aot::stopping() {
        return Some(0);
    }
    match crate::aot::serve(&dir, &host, port) {
        Ok(()) => Some(0),
        Err(e) => {
            // Legacy/partial payloads without a usable manifest keep the old
            // static preview behavior instead of failing to boot.
            eprintln!(
                "sofuu-web-server: AOT server unavailable ({}); falling back to preview",
                e
            );
            let opts = PreviewOptions {
                root: dir.clone(),
                port,
                host,
                mock: false,
                model: None,
                out: Some(dir),
            };
            match preview::serve_preview(&opts) {
                Ok(()) => Some(0),
                Err(e) => {
                    eprintln!("sofuu-web-server: {}", e);
                    Some(1)
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn archive_roundtrips() {
        let files = vec![
            ("a.txt".to_string(), b"hello".to_vec()),
            ("dir/b.bin".to_string(), vec![0u8, 255]),
        ];
        let enc = encode_archive(&files);
        assert_eq!(decode_archive(&enc).unwrap(), files);
    }

    #[test]
    fn payload_trailer_v2_is_found_verified_and_tampering_refused() {
        let dir = std::env::temp_dir().join(format!("sofuu-payload-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("fake-launcher");
        let files = vec![("x.txt".to_string(), b"x".to_vec())];
        let archive = encode_archive(&files);
        let elf_prefix = b"\x7fELF\x02\x01\x01";
        let mut data = elf_prefix.to_vec();
        // Non-macOS (ELF/PE) launchers skip Mach-O patching; the payload is
        // simply appended, then codesign padding may follow the trailer.
        append_web_trailer(&mut data, &archive).unwrap();
        assert!(
            !extend_linkedit_data(&mut data).unwrap(),
            "ELF bytes are not a Mach-O image; patching must be a no-op"
        );
        data.extend_from_slice(&[0u8; 33]); // codesign padding after the trailer
        fs::write(&p, &data).unwrap();
        let payload = read_payload(&p).unwrap().expect("trailer not found");
        assert_eq!(decode_archive(&payload).unwrap(), files);

        // Flip one archive byte: SFUUWEB2 checksum verification must fail.
        let mut bad = data.clone();
        bad[elf_prefix.len() + 2] ^= 0xff;
        fs::write(&p, &bad).unwrap();
        let err = read_payload(&p).unwrap_err();
        assert!(err.contains("ERR_WEB_INTEGRITY"), "{err}");

        let _ = fs::remove_file(&p);
    }

    #[test]
    fn macho_linkedit_extends_over_appended_payload() {
        let mut data = vec![0u8; 32 + 72];
        data[0..4].copy_from_slice(&0xfeed_facfu32.to_le_bytes());
        data[16..20].copy_from_slice(&1u32.to_le_bytes()); // ncmds = 1
        let off = 32usize;
        data[off..off + 4].copy_from_slice(&0x19u32.to_le_bytes());
        data[off + 4..off + 8].copy_from_slice(&72u32.to_le_bytes());
        data[off + 8..off + 18].copy_from_slice(b"__LINKEDIT");
        let old_vmsize: u64 = 0x1000;
        let fileoff: u64 = 64;
        data[off + 32..off + 40].copy_from_slice(&old_vmsize.to_le_bytes());
        data[off + 40..off + 48].copy_from_slice(&fileoff.to_le_bytes());
        data.extend_from_slice(&[0u8; 4096]);
        let grew = extend_linkedit_data(&mut data).unwrap();
        assert!(grew);
        let new_filesize = u64::from_le_bytes(data[off + 48..off + 56].try_into().unwrap());
        assert_eq!(new_filesize, data.len() as u64 - fileoff);
        let new_vmsize = u64::from_le_bytes(data[off + 32..off + 40].try_into().unwrap());
        assert!(new_vmsize >= new_filesize);
    }

    #[test]
    fn extract_guard_removes_directory_on_drop() {
        let dir = std::env::temp_dir().join(format!(
            "sofuu-web-guard-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("f"), b"x").unwrap();
        {
            let _g = ExtractGuard { dir: dir.clone() };
            assert!(dir.is_dir());
        }
        assert!(!dir.exists(), "ExtractGuard must remove the extracted dir");
    }

    #[test]
    fn decode_archive_rejects_zip_slip_and_overflow() {
        assert!(!is_safe_archive_path("../escape"));
        assert!(!is_safe_archive_path("/etc/passwd"));
        assert!(!is_safe_archive_path("a\\b"));
        assert!(!is_safe_archive_path("a\0b"));
        assert!(is_safe_archive_path("assets/app.js"));

        let bad = encode_archive(&[("../evil".to_string(), b"x".to_vec())]);
        assert!(decode_archive(&bad).is_none());

        let mut overflow = Vec::new();
        overflow.extend_from_slice(&1u32.to_le_bytes());
        overflow.extend_from_slice(&u32::MAX.to_le_bytes());
        assert!(decode_archive(&overflow).is_none());
    }
}
