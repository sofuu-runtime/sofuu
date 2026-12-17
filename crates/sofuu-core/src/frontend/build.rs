// Production build + preview CLI for the lean frontend runtime (`sofuu build` / `sofuu preview`).
//
// This is the Plan 1 bootstrap path. The richer Vite/Next-class engine lives in
// the `sofuu-web` companion; keeping the static build here means `sofuu build`
// also works before that companion is installed.

use std::fs;
use std::path::{Path, PathBuf};

use super::dev_server::{detect_entry_route, get_mime_type};
use super::runtime::render_html_shell;

#[derive(Debug, Clone)]
pub struct BuildReport {
    pub out_dir: PathBuf,
    pub files: Vec<String>,
    pub bytes: usize,
}

fn derive_title(name: &str) -> String {
    let mut out = String::new();
    for part in name.split(|c: char| c == '-' || c == '_' || c == '.') {
        if part.is_empty() { continue; }
        if !out.is_empty() { out.push(' '); }
        let mut chars = part.chars();
        if let Some(first) = chars.next() {
            out.extend(first.to_uppercase());
            out.push_str(chars.as_str());
        }
    }
    out.trim().to_string()
}

fn html_title(html: &str) -> Option<String> {
    let lower = html.to_ascii_lowercase();
    let start = lower.find("<title")?;
    let open_end = html[start..].find('>')? + start + 1;
    let close = lower[open_end..].find("</title>")? + open_end;
    let t = html[open_end..close].trim();
    if t.is_empty() { None } else { Some(t.to_string()) }
}

/// Title precedence: package.json `title` → index.html <title> → package.json
/// `name` (humanised) → the neutral default. Never a framework brand string.
pub fn app_title(root: &Path) -> String {
    if let Ok(s) = fs::read_to_string(root.join("package.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
            if let Some(t) = v.get("title").and_then(|x| x.as_str()) {
                if !t.trim().is_empty() { return t.trim().to_string(); }
            }
            if let Ok(html) = fs::read_to_string(root.join("index.html")) {
                if let Some(t) = html_title(&html) { return t; }
            }
            if let Some(n) = v.get("name").and_then(|x| x.as_str()) {
                if !n.trim().is_empty() { return derive_title(n.trim()); }
            }
        }
    }
    if let Ok(html) = fs::read_to_string(root.join("index.html")) {
        if let Some(t) = html_title(&html) { return t; }
    }
    "Sofuu App".to_string()
}

fn safe_out_dir(root: &Path, out: &Path) -> bool {
    let root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let abs = if out.is_absolute() { out.to_path_buf() } else { root.join(out) };
    let probe = if abs.exists() { abs.canonicalize().unwrap_or(abs.clone()) } else {
        match abs.parent().and_then(|p| p.canonicalize().ok()) {
            Some(p) => p.join(abs.file_name().unwrap_or_default()),
            None => abs.clone(),
        }
    };
    if probe == root || root.starts_with(&probe) { return false; }
    for src in [root.join("app"), root.join("pages"), root.join("src"), root.join("public")] {
        if let Ok(c) = src.canonicalize() {
            if probe == c || probe.starts_with(&c) { return false; }
        }
    }
    true
}

fn copy_public(src: &Path, dst: &Path, files: &mut Vec<String>, bytes: &mut usize) -> Result<(), String> {
    if !src.is_dir() { return Ok(()); }
    let entries = fs::read_dir(src).map_err(|e| format!("read {}: {e}", src.display()))?;
    for ent in entries {
        let ent = ent.map_err(|e| e.to_string())?;
        let ty = ent.file_type().map_err(|e| e.to_string())?;
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        if ty.is_symlink() { continue; }
        let d = dst.join(&name);
        if ty.is_dir() {
            fs::create_dir_all(&d).map_err(|e| e.to_string())?;
            copy_public(&p, &d, files, bytes)?;
        } else if ty.is_file() {
            let data = fs::read(&p).map_err(|e| e.to_string())?;
            fs::write(&d, &data).map_err(|e| e.to_string())?;
            *bytes += data.len();
            files.push(name);
        }
    }
    Ok(())
}

fn bootstrap_script() -> &'static str {
r#"const ui = await import('/_sofuu/ui.js');
const reactDefault = ui.default || ui.React || ui;
const uiNs = Object.assign({}, ui, { default: reactDefault });
const reactDom = Object.assign({}, ui.ReactDOM || {}, { default: ui.ReactDOM || reactDefault });
const map = {
  'sofuu/ui': uiNs, 'sofuu/ai': uiNs, 'sofuu/router': uiNs, 'sofuu/store': uiNs,
  'react': uiNs, 'react-dom': reactDom, 'react-dom/client': reactDom,
  'react/jsx-runtime': uiNs, 'react/jsx-dev-runtime': uiNs,
  'preact': uiNs, 'preact/hooks': uiNs,
  'swr': Object.assign({}, uiNs, { default: ui.useQuery || ui.default }),
  '@sofuu/runtime': uiNs, '@sofuu/ai': uiNs, '@sofuu/ui': uiNs,
};
globalThis.__sofuu_node_modules = Object.assign(globalThis.__sofuu_node_modules || {}, map);
globalThis.sofuu = Object.assign(globalThis.sofuu || {}, { ui: uiNs, ai: uiNs, router: uiNs, store: uiNs });
if (!globalThis.h) globalThis.h = ui.h;
if (!globalThis.Fragment) globalThis.Fragment = ui.Fragment;
await import('/_sofuu/app.js');
const entry = globalThis.__SOFUU_APP__ || {};
const root = document.getElementById('root');
if (root) {
  const roots = [];
  let def = entry.default;
  if (def && typeof def === 'object' && def.default) def = def.default;
  if (def) roots.push(def);
  if (!roots.length) {
    const named = ['Page', 'page', 'App', 'Component', 'Root'];
    for (let i = 0; i < named.length; i++) {
      const candidate = entry[named[i]];
      if (candidate && roots.indexOf(candidate) < 0) roots.push(candidate);
    }
  }
  if (!roots.length) {
    const skip = { metadata: 1, generateMetadata: 1, generateStaticParams: 1, config: 1, dynamic: 1, revalidate: 1, fetch: 1, runtime: 1, preferredRegion: 1, maxDuration: 1 };
    const keys = Object.keys(entry);
    for (let i = 0; i < keys.length; i++) {
      if (keys[i] === 'default' || keys[i] === '__esModule' || skip[keys[i]]) continue;
      const value = entry[keys[i]];
      if (typeof value === 'function' || (value && typeof value === 'object' && (value.$$typeof || value.type))) roots.push(value);
    }
  }
  const props = { params: {}, searchParams: {} };
  for (let i = 0; i < roots.length; i++) {
    let host = root;
    if (roots.length > 1) {
      host = document.createElement('div');
      host.setAttribute('data-sofuu-root', String(i));
      root.appendChild(host);
    }
    const C = roots[i];
    ui.render(typeof C === 'function' ? ui.h(C, props) : C, host);
  }
  if (!roots.length) console.warn('[sofuu] app module has no default or named root export to mount');
}
"#
}

pub fn build_html(title: &str) -> String {
    let base = render_html_shell("/_sofuu/app.js", title);
    let script_start = "  <script type=\"module\">";
    let script_end = "  </script>";
    let Some(a) = base.find(script_start) else { return base; };
    let Some(rel) = base[a..].find(script_end) else { return base; };
    let b = a + rel + script_end.len();
    let mut html = format!("{}{}{}", &base[..a], format!("  <script type=\"module\">\n{}\n  </script>", bootstrap_script()), &base[b..]);
    // A production build never polls the dev SSE endpoint.
    if let Some(live) = html.find("  <script>\n    (() => {") {
        if let Some(r) = html[live..].find("  </script>") {
            html.replace_range(live..live + r + "  </script>".len(), "");
        }
    }
    html
}

/// Walk `public/` and copy assets byte-for-byte into the output directory.
pub fn copy_public_assets(root: &Path, out_dir: &Path) -> Result<usize, String> {
    let mut files = Vec::new();
    let mut bytes = 0usize;
    copy_public(&root.join("public"), out_dir, &mut files, &mut bytes)?;
    Ok(bytes)
}

/// Emit `dist/index.html`, `dist/_sofuu/ui.js`, `dist/_sofuu/app.js` and the
/// contents of `public/` for the single-page entry route.
pub fn build_app(root_dir: &Path, out_dir: &Path) -> Result<BuildReport, String> {
    let root = root_dir.canonicalize().map_err(|e| format!("cannot resolve {}: {e}", root_dir.display()))?;
    if !root.is_dir() { return Err(format!("not a directory: {}", root.display())); }
    let out_abs = if out_dir.is_absolute() { out_dir.to_path_buf() } else { root.join(out_dir) };
    if !safe_out_dir(&root, &out_abs) { return Err(format!("refusing to clean unsafe output directory: {}", out_abs.display())); }
    let route = detect_entry_route(&root);
    let entry = root.join(route.trim_start_matches('/'));
    if !entry.is_file() {
        return Err("no app entry found (looked for app/page.{jsx,tsx,js}, pages/index.*, src/App.*)".to_string());
    }
    let bundle = crate::bundler::bundle(&entry, &|d, s| crate::npm::npm_resolve(d, s))?;
    if out_abs.exists() {
        fs::remove_dir_all(&out_abs).map_err(|e| format!("clean {}: {e}", out_abs.display()))?;
    }
    fs::create_dir_all(out_abs.join("_sofuu")).map_err(|e| e.to_string())?;
    let title = app_title(&root);
    let html = build_html(&title);
    let ui = super::runtime::get_ui_js();
    let mut files: Vec<String> = vec!["index.html".into(), "_sofuu/ui.js".into(), "_sofuu/app.js".into()];
    fs::write(out_abs.join("index.html"), html.as_bytes()).map_err(|e| e.to_string())?;
    fs::write(out_abs.join("_sofuu/ui.js"), ui.as_bytes()).map_err(|e| e.to_string())?;
    fs::write(out_abs.join("_sofuu/app.js"), bundle.as_bytes()).map_err(|e| e.to_string())?;
    let mut bytes = html.len() + ui.len() + bundle.len();
    copy_public(&root.join("public"), &out_abs, &mut files, &mut bytes)?;
    Ok(BuildReport { out_dir: out_abs, files, bytes })
}

pub fn print_build_help() {
    println!("Usage: sofuu build [dir] [-o <out>]\n\nEmit a production static bundle: index.html, _sofuu/ui.js, bundled app.js and public/ assets.");
}

pub fn run_build_cli(args: &[String]) -> i32 {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut root = None; let mut out = None; let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => { print_build_help(); return 0; }
            "-o" | "--out" | "--out-dir" => {
                if i + 1 < args.len() { out = Some(PathBuf::from(&args[i + 1])); i += 2; } else { eprintln!("sofuu build: -o needs a directory"); return 2; }
            }
            a if a.starts_with("-") => { i += 1; }
            a => { root = Some(PathBuf::from(a)); i += 1; }
        }
    }
    let root = root.unwrap_or_else(|| PathBuf::from("."));
    let root_abs = if root.is_absolute() { root.clone() } else { cwd.join(&root) };
    let out_abs = match out { Some(o) => if o.is_absolute() { o } else { cwd.join(o) }, None => root_abs.join("dist") };
    match build_app(&root_abs, &out_abs) {
        Ok(rep) => {
            println!("  built {} files → {} ({} bytes)", rep.files.len(), rep.out_dir.display(), rep.bytes);
            0
        }
        Err(e) => { eprintln!("sofuu build: {e}"); 1 }
    }
}

pub fn run_preview_cli(args: &[String]) -> i32 {
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut root = None; let mut port = 3000u16; let mut host = "127.0.0.1".to_string();
    let mut model = None; let mut mock = false; let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                println!("Usage: sofuu preview [dir] [-p <port>] [--host <addr>] [--model <gguf>] [--mock]\n\nServe a `sofuu build` output without file-watch polling.");
                return 0;
            }
            "-p" | "--port" => { port = args.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(3000); i += 2; }
            "--host" => { if let Some(h) = args.get(i + 1) { host = h.clone(); } i += 2; }
            "--model" | "-m" => { model = args.get(i + 1).map(PathBuf::from); i += 2; }
            "--mock" => { mock = true; i += 1; }
            a if a.starts_with("-") => { i += 1; }
            a => { root = Some(PathBuf::from(a)); i += 1; }
        }
    }
    let root_abs = match root { Some(r) if r.is_absolute() => r, Some(r) => cwd.join(r), None => cwd };
    let cfg = super::dev_server::PreviewConfig { root_dir: root_abs, host, port, model_path: model, mock };
    match super::dev_server::start_preview_server(cfg) {
        Ok(()) => 0,
        Err(e) => { eprintln!("sofuu preview: {e}"); 1 }
    }
}

/// Serve one file out of a built dist directory. Returns (mime, bytes).
pub fn read_dist_file(dist: &Path, url_path: &str) -> Option<(String, Vec<u8>)> {
    let clean = url_path.trim_start_matches('/');
    let clean = if clean.is_empty() { "index.html" } else { clean };
    let candidates = if clean.ends_with('/') {
        vec![format!("{}index.html", clean)]
    } else {
        vec![clean.to_string(), format!("{clean}/index.html")]
    };
    for c in candidates {
        if c.contains("..") { continue; }
        let p = dist.join(&c);
        let Ok(canon) = p.canonicalize() else { continue; };
        if !canon.starts_with(dist) { continue; }
        if canon.is_file() {
            let ext = canon.extension().and_then(|e| e.to_str()).unwrap_or("");
            return Some((get_mime_type(ext).to_string(), fs::read(&canon).ok()?));
        }
    }
    None
}
#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("sofuu-build-fallback-{}-{}", tag, std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(p.join("app")).unwrap();
        p
    }

    #[test]
    fn bootstrap_script_mounts_default_and_named_root_exports() {
        let js = bootstrap_script();
        assert!(js.contains("globalThis.__SOFUU_APP__"));
        assert!(js.contains("entry.default"));
        assert!(js.contains("'Page'"));
        assert!(js.contains("document.getElementById('root')"));
        assert!(js.contains("ui.render(typeof C === 'function' ? ui.h(C, props) : C, host)"));
        assert!(js.contains("await import('/_sofuu/app.js')"));
    }

    #[test]
    fn build_app_fallback_bundle_exposes_default_export_and_mounts_it() {
        let root = temp_root("default");
        fs::write(root.join("app/page.tsx"), "export default function App() { return <main>hello</main>; }\n").unwrap();
        let out = root.join("dist");
        let rep = build_app(&root, &out).expect("build_app");
        let html = fs::read_to_string(out.join("index.html")).unwrap();
        let js = fs::read_to_string(out.join("_sofuu/app.js")).unwrap();
        assert!(rep.files.iter().any(|f| f == "index.html"));
        assert!(html.contains("globalThis.__SOFUU_APP__"));
        assert!(html.contains("const roots = [];"));
        assert!(js.contains("globalThis.__SOFUU_APP__=__entry"));
        assert!(js.contains("exports.default"));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_app_fallback_supports_named_root_exports() {
        let root = temp_root("named");
        fs::write(root.join("app/page.tsx"), "export function Page() { return <h1>named</h1>; }\n").unwrap();
        let out = root.join("dist");
        build_app(&root, &out).expect("build_app");
        let js = fs::read_to_string(out.join("_sofuu/app.js")).unwrap();
        assert!(js.contains("exports.Page"));
        let _ = fs::remove_dir_all(&root);
    }
}