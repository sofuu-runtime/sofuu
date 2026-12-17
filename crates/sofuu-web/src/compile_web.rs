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
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::build::{self, BuildOptions};
use crate::config::LoadedConfig;
use crate::preview::{self, PreviewOptions};
use crate::qjs::{self, Qjs};
use crate::router;
use crate::ssr;

const MAGIC: &[u8; 8] = b"SFUUWEB1";
const LAUNCHER_NAME: &str = "sofuu-web-server";
/// How far back from EOF we look for the trailer (codesign appends a blob
/// after the payload on macOS, so the trailer is not exactly at EOF).
const TRAILER_WINDOW: usize = 1 << 20;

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
        let dest = out_dir.join("_sofuu").join("aot").join("brain.qtsq");
        if let Some(parent) = dest.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create {}: {}", parent.display(), e))?;
        }
        fs::copy(b, &dest)
            .map_err(|e| format!("cannot copy --embed-brain {}: {}", b.display(), e))?;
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
    let mut page_entries: Vec<(String, String, bool)> = Vec::new();
    for page in &routes.pages {
        let eu = ssr::entry_url(page);
        let m = ssr::build_module_map(&cfg, &routes, &eu)
            .map_err(|e| format!("{}: {}", page.pattern, e))?;
        for (k, v) in m {
            map.entry(k).or_insert(v);
        }
        page_entries.push((
            page.pattern.clone(),
            eu,
            !router::route_ssr_disabled(&cfg, page),
        ));
    }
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
        .map(|(pattern, eu, ssr)| {
            json!({
                "pattern": pattern,
                "entry": eu,
                "bytecode": modules_manifest.get(eu).cloned().unwrap_or(Value::Null),
                "ssr": ssr,
            })
        })
        .collect();
    let manifest = json!({
        "format": "sofuu-web-aot/1",
        "generator": "sofuu-web compile --web",
        "pages": pages_json,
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

fn decode_archive(buf: &[u8]) -> Option<Vec<(String, Vec<u8>)>> {
    let mut at = 0usize;
    let n = u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?) as usize;
    at += 4;
    let mut out = Vec::with_capacity(n.min(4096));
    for _ in 0..n {
        let plen = u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?) as usize;
        at += 4;
        let path = String::from_utf8(buf.get(at..at + plen)?.to_vec()).ok()?;
        at += plen;
        let dlen = u32::from_le_bytes(buf.get(at..at + 4)?.try_into().ok()?) as usize;
        at += 4;
        let data = buf.get(at..at + dlen)?.to_vec();
        at += dlen;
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
    {
        let mut f = fs::OpenOptions::new()
            .append(true)
            .open(&dest)
            .map_err(|e| e.to_string())?;
        f.write_all(&archive).map_err(|e| e.to_string())?;
        f.write_all(&(archive.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.write_all(MAGIC).map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o755)).map_err(|e| e.to_string())?;
    }
    #[cfg(target_os = "macos")]
    {
        extend_linkedit(&dest)?;
        sign_adhoc(&dest)?;
    }
    Ok(dest)
}

/// Grow the __LINKEDIT segment's `filesize` to cover the appended payload so
/// that codesign can produce a valid ad-hoc signature for the whole file.
#[cfg(target_os = "macos")]
fn extend_linkedit(path: &Path) -> Result<(), String> {
    fn u32_at(b: &[u8], at: usize) -> Result<u32, String> {
        Ok(u32::from_le_bytes(
            b.get(at..at + 4)
                .ok_or("truncated Mach-O")?
                .try_into()
                .unwrap(),
        ))
    }
    fn u64_at(b: &[u8], at: usize) -> Result<u64, String> {
        Ok(u64::from_le_bytes(
            b.get(at..at + 8)
                .ok_or("truncated Mach-O")?
                .try_into()
                .unwrap(),
        ))
    }
    let mut data = fs::read(path).map_err(|e| e.to_string())?;
    if data.len() < 32 || u32_at(&data, 0)? != 0xfeed_facf {
        return Ok(()); // not a 64-bit Mach-O; leave it alone
    }
    let ncmds = u32_at(&data, 16)? as usize;
    let mut off = 32usize;
    for _ in 0..ncmds {
        let cmd = u32_at(&data, off)?;
        let cmdsize = u32_at(&data, off + 4)? as usize;
        if cmdsize < 8 {
            break;
        }
        if cmd == 0x19 && data.len() >= off + 72 {
            let name = &data[off + 8..off + 24];
            if name.starts_with(b"__LINKEDIT") {
                let old_vmsize = u64_at(&data, off + 32)?;
                let fileoff = u64_at(&data, off + 40)?;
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
                fs::write(path, &data).map_err(|e| e.to_string())?;
                return Ok(());
            }
        }
        off += cmdsize;
    }
    Err(format!(
        "sofuu-web compile: no __LINKEDIT segment in {}",
        path.display()
    ))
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

/// Find the payload trailer in a launcher file (tolerates the codesign blob
/// that macOS appends after the trailer).
fn read_payload(exe: &Path) -> Option<Vec<u8>> {
    let mut f = fs::File::open(exe).ok()?;
    let len = f.metadata().ok()?.len() as usize;
    if len < 16 {
        return None;
    }
    let win = len.min(TRAILER_WINDOW);
    f.seek(SeekFrom::Start((len - win) as u64)).ok()?;
    let mut buf = vec![0u8; win];
    f.read_exact(&mut buf).ok()?;
    let pos = buf.windows(8).rposition(|w| w == MAGIC)?;
    if pos < 8 {
        return None;
    }
    let plen = u64::from_le_bytes(buf[pos - 8..pos].try_into().ok()?) as usize;
    let abs_magic = (len - win) + pos;
    let abs_start = abs_magic.checked_sub(8)?.checked_sub(plen)?;
    let mut payload = vec![0u8; plen];
    f.seek(SeekFrom::Start(abs_start as u64)).ok()?;
    f.read_exact(&mut payload).ok()?;
    Some(payload)
}

/// Called at the top of main: if this executable carries an AOT payload,
/// extract it and serve page routes from its bytecode manifest (crate::aot),
/// with the preview server as the fallback.
pub fn try_serve_embedded() -> Option<i32> {
    let exe = std::env::current_exe().ok()?;
    let payload = read_payload(&exe)?;
    let files = match decode_archive(&payload) {
        Some(f) => f,
        None => {
            eprintln!("sofuu-web-server: embedded payload is corrupted");
            return Some(1);
        }
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut port = 0u16;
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
                        port = p;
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
    let dir = std::env::temp_dir().join(format!("sofuu-web-aot-{}-{}", std::process::id(), stamp));
    for (rel, data) in &files {
        let dest = dir.join(rel);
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
    fn payload_trailer_is_found_given_codesign_padding() {
        let dir = std::env::temp_dir().join(format!("sofuu-payload-test-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("fake-launcher");
        let files = vec![("x.txt".to_string(), b"x".to_vec())];
        let archive = encode_archive(&files);
        let mut data = b"ELFJUNK".to_vec();
        data.extend_from_slice(&archive);
        data.extend_from_slice(&(archive.len() as u64).to_le_bytes());
        data.extend_from_slice(MAGIC);
        data.extend_from_slice(&[0u8; 33]); // codesign padding after the trailer
        fs::write(&p, &data).unwrap();
        let payload = read_payload(&p).expect("trailer not found");
        assert_eq!(decode_archive(&payload).unwrap(), files);
        let _ = fs::remove_file(&p);
    }
}
