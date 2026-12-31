// lint_cmd.rs - `sofuu lint`: the reliability, safety & contract linter.
//
// PLAN-SOFUU-LINT-AND-TEST-CLI Part I. One static pipeline over the
// artifacts a Sofuu project actually ships:
//
//   .js/.ts/.mjs       parse with the engine's own parser (sofuu.parse),
//                      relative-import graph, empty-catch guard, R7 policy
//                      requirements, finite-budget / latency traps
//   .kaze              the Kaze checker, secret & endpoint scan, literal
//                      parameter defaults
//   plugins/*          export shape + define* registration
//   configs/manifests  JSON, policy schema + wildcards, channels schema,
//                      secret leakage, optional brain compatibility
//
// Deliberately NOT a formatter: whitespace/semicolon aesthetics belong to
// Biome/ESLint/Prettier, and every cosmetic rule costs binary bytes under
// the 5.65 MiB cap.
//
// Exit codes (the documented CLI contract):
//   0  all checks passed
//   1  lint violation (warnings count only under --strict)
//   2  invalid CLI usage, or a BLOCKED prerequisite under --strict
//
// The policy requirement scan is this module's own (it lives in the binary
// crate and could borrow cli_protocols::scan_source, but that helper is
// private to a sibling module and its shape is R7-audit specific). The
// decisions themselves are NOT re-derived: every requirement goes through
// `rt::policy::evaluate`, the same evaluator `sofuu policy check` uses.

use std::path::{Path, PathBuf};

use sofuu_ffi::SofuuRuntime;

pub const USAGE: &str = "\
Usage: sofuu lint [paths...] [--policy <file>] [--brain <path>] [--strict] [--json]

Static reliability, safety and contract checks for Sofuu projects.

Targets (default: .):
  *.js *.ts *.mjs   engine parse, relative imports, empty catch, R7 policy
                    requirements, finite budgets, fetch timeouts, env forwarding,
                    unbounded growth, floating promises, sync I/O in hot paths
  *.kaze            Kaze check, secret scan, hardcoded endpoints, literal defaults
  plugins/*         export shape and define* registration
  *.json            package.json / sofuu.policy.json / channels.json schemas,
                    secret leakage, policy wildcards, brain compatibility

Flags:
  --policy <file>   policy document for the capability cross-check
                    (default: the layered ~/.sofuu + .sofuu policy)
  --brain <path>    verify a QTSQ brain manifest header (dimension/space)
  --strict          promote warnings and BLOCKED prerequisites to failure
  --json            machine-readable report (versioned envelope)
  -h, --help        this help

Exit codes: 0 pass · 1 violation · 2 usage / BLOCKED under --strict";

// ── CLI ──────────────────────────────────────────────────────────

#[derive(Default, Clone)]
struct Options {
    paths: Vec<String>,
    policy: Option<String>,
    brain: Option<String>,
    strict: bool,
    json: bool,
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--strict" => o.strict = true,
            "--json" => o.json = true,
            "--policy" => {
                i += 1;
                let v = args.get(i).ok_or("--policy needs a file argument")?;
                o.policy = Some(v.clone());
            }
            "--brain" => {
                i += 1;
                let v = args.get(i).ok_or("--brain needs a path argument")?;
                o.brain = Some(v.clone());
            }
            a if a.starts_with("--policy=") => o.policy = Some(a["--policy=".len()..].to_string()),
            a if a.starts_with("--brain=") => o.brain = Some(a["--brain=".len()..].to_string()),
            a if a.starts_with('-') && a != "-" => return Err(format!("unknown flag '{a}'")),
            a => o.paths.push(a.to_string()),
        }
        i += 1;
    }
    Ok(o)
}

/// Quote and escape a string for JSON output. The worker protocol is built
/// by hand instead of through `serde_json::json!` so each emitted event does
/// not pull a value-construction tree into the binary.
pub(crate) fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

// ── Findings ────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum Severity {
    Error,
    Warn,
}

impl Severity {
    fn as_str(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warn => "warn",
        }
    }
}

struct Finding {
    severity: Severity,
    /// A prerequisite could not be checked at all (missing engine, policy…).
    /// Reported as its own category and exit 2 under --strict.
    blocked: bool,
    code: &'static str,
    rule: &'static str,
    file: String,
    line: usize,
    col: usize,
    message: String,
    hint: String,
}

#[allow(clippy::too_many_arguments)]
fn push(
    out: &mut Vec<Finding>,
    severity: Severity,
    blocked: bool,
    code: &'static str,
    rule: &'static str,
    file: &str,
    line: usize,
    col: usize,
    message: impl Into<String>,
    hint: impl Into<String>,
) {
    out.push(Finding {
        severity,
        blocked,
        code,
        rule,
        file: file.to_string(),
        line,
        col,
        message: message.into(),
        hint: hint.into(),
    });
}

// ── Entry point ─────────────────────────────────────────────────

pub fn print_help() {
    println!("{USAGE}");
}

pub fn run(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return 0;
    }
    let opts = match parse_args(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("\x1b[31mError:\x1b[0m {e}");
            eprintln!("{USAGE}");
            return 2;
        }
    };

    let roots: Vec<String> = if opts.paths.is_empty() {
        vec![".".to_string()]
    } else {
        opts.paths.clone()
    };
    let mut files: Vec<PathBuf> = Vec::new();
    for root in &roots {
        let p = Path::new(root);
        if !p.exists() {
            eprintln!("\x1b[31mError:\x1b[0m path '{root}' does not exist");
            return 2;
        }
        walk(p, &mut files);
    }
    files.sort();
    files.dedup();

    let mut findings: Vec<Finding> = Vec::new();

    // Policy for the capability cross-check. An explicit --policy wins; on
    // disk the user layer is merged under the project layer exactly like the
    // runtime does it. None means "no policy document exists", which is a
    // BLOCKED prerequisite, not an implicit allow.
    let policy: Option<serde_json::Value> = match &opts.policy {
        Some(p) => match crate::rt::policy::layered_policy_from_paths(Some(PathBuf::from(p)), None) {
            Ok(v) => Some(v),
            Err(e) => {
                push(
                    &mut findings,
                    Severity::Error,
                    false,
                    "LINT_CONFIG_SCHEMA",
                    "policy/schema",
                    p,
                    1,
                    1,
                    e,
                    "fix the policy document (sofuu policy check <file> reports the same error)",
                );
                None
            }
        },
        None => {
            let user = std::env::var("HOME")
                .ok()
                .map(|h| PathBuf::from(h).join(".sofuu/policy.json"));
            let project = std::env::current_dir()
                .ok()
                .map(|c| c.join(".sofuu/policy.json"));
            let present = |p: &Option<PathBuf>| p.as_ref().map(|p| p.is_file()).unwrap_or(false);
            if present(&user) || present(&project) {
                match crate::rt::policy::layered_policy_from_paths(user, project) {
                    Ok(v) => Some(v),
                    Err(e) => {
                        push(
                            &mut findings,
                            Severity::Error,
                            false,
                            "LINT_CONFIG_SCHEMA",
                            "policy/schema",
                            ".sofuu/policy.json",
                            1,
                            1,
                            e,
                            "the runtime refuses this policy too; fix it before shipping",
                        );
                        None
                    }
                }
            } else {
                None
            }
        }
    };

    let mut rt: Option<SofuuRuntime> = None;
    let mut cap_checks_without_policy = 0usize;
    let mut files_scanned = 0usize;

    for path in &files {
        let display = path.to_string_lossy().to_string();
        match classify(path) {
            Kind::Ignored => continue,
            Kind::Js { ts } => {
                files_scanned += 1;
                let code = match read_text(path, &display, &mut findings) {
                    Some(c) => c,
                    None => continue,
                };
                if rt.is_none() {
                    rt = SofuuRuntime::init();
                }
                match rt.as_ref() {
                    Some(r) => check_js(&display, &code, ts, r, policy.as_ref(), &mut findings),
                    None => push(
                        &mut findings,
                        Severity::Warn,
                        true,
                        "LINT_ENGINE",
                        "runtime/init",
                        &display,
                        1,
                        1,
                        "the QuickJS engine could not be initialized; the file was not parsed",
                        "fix the runtime build/installation, then re-run",
                    ),
                }
                if policy.is_none() {
                    cap_checks_without_policy += 1;
                }
            }
            Kind::Kaze => {
                files_scanned += 1;
                if let Some(code) = read_text(path, &display, &mut findings) {
                    check_kaze(&display, &code, &mut findings);
                }
            }
            Kind::Plugin => {
                files_scanned += 1;
                if let Some(code) = read_text(path, &display, &mut findings) {
                    check_plugin_static(&display, &code, &mut findings);
                    check_plugin_runtime(&display, &mut findings);
                }
            }
            Kind::Config(kind) => {
                files_scanned += 1;
                check_config(kind, path, &display, &mut findings);
            }
            Kind::Json => {
                files_scanned += 1;
                if let Some(code) = read_text(path, &display, &mut findings) {
                    check_generic_json(&display, &code, &mut findings);
                }
            }
        }
    }

    if cap_checks_without_policy > 0 {
        push(
            &mut findings,
            Severity::Warn,
            true,
            "LINT_POLICY_ABSENT",
            "policy/prerequisite",
            "(policy)",
            1,
            1,
            format!(
                "{cap_checks_without_policy} JavaScript file(s) could not be cross-checked: no policy document was found"
            ),
            "pass --policy <file> or create .sofuu/policy.json (sofuu policy init)",
        );
    }

    if let Some(brain) = &opts.brain {
        #[cfg(has_qtsq)]
        check_brain(brain, &mut findings);
        #[cfg(not(has_qtsq))]
        push(
            &mut findings,
            Severity::Error,
            false,
            "LINT_BRAIN",
            "brain/codec",
            brain,
            1,
            1,
            "this build has no QTSQ codec, so it cannot inspect a brain store",
            "use a QTSQ-enabled build (SOFUU_QTSQ_DIR) for `lint --brain`",
        );
    }

    emit(findings, opts.json, opts.strict, files_scanned)
}

// ── Target discovery ───────────────────────────────────────────

pub(crate) fn walk(path: &Path, out: &mut Vec<PathBuf>) {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(_) => return,
    };
    if meta.file_type().is_symlink() {
        // Never follow links: a link cycle would recurse forever, and linting
        // outside the tree the caller named is surprising.
        return;
    }
    if meta.is_dir() {
        if matches!(name, ".git" | "node_modules" | "target" | ".sofuu") {
            return;
        }
        let mut entries: Vec<PathBuf> = match std::fs::read_dir(path) {
            Ok(rd) => rd.flatten().map(|e| e.path()).collect(),
            Err(_) => return,
        };
        entries.sort();
        for e in entries {
            walk(&e, out);
        }
    } else if meta.is_file() {
        out.push(path.to_path_buf());
    }
}

#[derive(Clone, Copy)]
enum ConfigKind {
    Package,
    Policy,
    Channels,
}

enum Kind {
    Js { ts: bool },
    Kaze,
    Plugin,
    Config(ConfigKind),
    Json,
    Ignored,
}

fn classify(path: &Path) -> Kind {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    let in_plugins = path.components().any(|c| c.as_os_str() == "plugins");
    match ext {
        "js" | "mjs" | "cjs" | "ts" if in_plugins => Kind::Plugin,
        "js" | "mjs" | "cjs" => Kind::Js { ts: false },
        "ts" => Kind::Js { ts: true },
        "kaze" => Kind::Kaze,
        "json" => match name {
            "package.json" => Kind::Config(ConfigKind::Package),
            "sofuu.policy.json" | "policy.json" => Kind::Config(ConfigKind::Policy),
            "channels.json" => Kind::Config(ConfigKind::Channels),
            _ => Kind::Json,
        },
        _ => Kind::Ignored,
    }
}

fn read_text(path: &Path, display: &str, findings: &mut Vec<Finding>) -> Option<String> {
    match std::fs::read(path) {
        Ok(bytes) => match String::from_utf8(bytes) {
            Ok(s) => Some(s),
            Err(_) => {
                push(
                    findings,
                    Severity::Warn,
                    false,
                    "LINT_IO",
                    "io/utf8",
                    display,
                    1,
                    1,
                    "file is not valid UTF-8; skipped",
                    "lint only supports text sources",
                );
                None
            }
        },
        Err(e) => {
            push(
                findings,
                Severity::Error,
                false,
                "LINT_IO",
                "io/read",
                display,
                1,
                1,
                format!("cannot read file: {e}"),
                "check the path and permissions",
            );
            None
        }
    }
}

// ── JS / TS ─────────────────────────────────────────────────────

fn check_js(
    path: &str,
    code: &str,
    ts: bool,
    rt: &SofuuRuntime,
    policy: Option<&serde_json::Value>,
    findings: &mut Vec<Finding>,
) {
    parse_js(path, code, ts, rt, findings);
    check_imports(path, code, findings);
    check_swallows(path, code, findings);
    check_capabilities(path, code, policy, findings);
    check_budget_traps(path, code, findings);
}

fn js_parse(
    rt: &SofuuRuntime,
    path: &str,
    code: &str,
    ts: bool,
    module: bool,
) -> Option<serde_json::Value> {
    let code_json = serde_json::to_string(code).ok()?;
    let path_json = serde_json::to_string(path).ok()?;
    let expr = format!(
        "JSON.stringify(sofuu.parse({code_json}, {{ts:{ts}, module:{module}, filename:{path_json}}}))"
    );
    let out = rt.eval_string_value(&expr)?;
    serde_json::from_str(&out).ok()
}

fn parse_js(path: &str, code: &str, ts: bool, rt: &SofuuRuntime, findings: &mut Vec<Finding>) {
    let forced_module = path.ends_with(".mjs");
    let mut verdict = js_parse(rt, path, code, ts, forced_module);
    // A file that uses ESM syntax only parses as a module. Try the module
    // context before reporting the script-context syntax error.
    if !forced_module {
        if let Some(v) = &verdict {
            if v.get("ok").and_then(|b| b.as_bool()) != Some(true) {
                if let Some(m) = js_parse(rt, path, code, ts, true) {
                    let m_ok = m.get("ok").and_then(|b| b.as_bool()) == Some(true);
                    let script_err = v.get("type").and_then(|t| t.as_str()) == Some("SyntaxError");
                    if m_ok || script_err {
                        verdict = Some(m);
                    }
                }
            }
        }
    }
    let Some(v) = verdict else {
        push(
            findings,
            Severity::Warn,
            true,
            "LINT_ENGINE",
            "runtime/parse",
            path,
            1,
            1,
            "the parse-only engine call returned no verdict",
            "this is a runtime failure, not a verdict about the file",
        );
        return;
    };
    if v.get("ok").and_then(|b| b.as_bool()) == Some(true) {
        return;
    }
    let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("Error");
    let msg = v
        .get("error")
        .and_then(|e| e.as_str())
        .unwrap_or("parse failed");
    let line = v.get("line").and_then(|l| l.as_u64()).unwrap_or(1) as usize;
    if ty == "SyntaxError" {
        push(
            findings,
            Severity::Error,
            false,
            "LINT_PARSE",
            "syntax/parse",
            path,
            line,
            1,
            msg,
            "the runtime would refuse this file at load time; fix the syntax",
        );
    } else {
        // Module compilation resolves imports; a missing dependency is not a
        // syntax error. rt/syntax.rs documents the same distinction.
        push(
            findings,
            Severity::Warn,
            false,
            "LINT_PARSE_UNVERIFIED",
            "syntax/unverified",
            path,
            line,
            1,
            format!("{ty}: {msg}"),
            "the file could not be verified because a dependency or context is missing; it is not reported as broken",
        );
    }
}

/// The import graph is extracted by the REAL bundler
/// (`bundler::collect_specifiers`), so lint and `sofuu bundle` can never
/// disagree about what a file imports (multiline imports, dynamic
/// `import()`, comments and template literals included). Resolution stays
/// local: a relative specifier must name a file; bare specifiers are the
/// engine's/npm's job at runtime.
fn check_imports(path: &str, code: &str, findings: &mut Vec<Finding>) {
    let base = Path::new(path).parent().unwrap_or(Path::new("."));
    for spec in crate::bundler::collect_specifiers(code) {
        if !spec.spec.starts_with('.') {
            continue;
        }
        let clean = spec.spec.split(['?', '#']).next().unwrap_or(&spec.spec);
        if !resolve_relative(base, clean) {
            let line = code
                .lines()
                .position(|l| l.contains(&spec.spec))
                .map(|i| i + 1)
                .unwrap_or(1);
            push(
                findings,
                Severity::Warn,
                false,
                "LINT_IMPORT",
                "imports/resolve",
                path,
                line,
                1,
                format!(
                    "relative import '{}' does not resolve to a file{}",
                    spec.spec,
                    if spec.is_dynamic { " (dynamic)" } else { "" }
                ),
                "fix the path or add the missing module; the runtime would fail at load",
            );
        }
    }
}

fn resolve_relative(base: &Path, spec: &str) -> bool {
    let p = base.join(spec);
    if p.is_file() {
        return true;
    }
    for ext in ["js", "ts", "mjs", "cjs", "json", "kaze"] {
        if p.with_extension(ext).is_file() {
            return true;
        }
    }
    for idx in ["index.js", "index.ts", "index.mjs"] {
        if p.join(idx).is_file() {
            return true;
        }
    }
    false
}

// ── JS lexical helpers ─────────────────────────────────────────

/// One lexer, two masks. It blanks comments, and string/template/regex
/// bodies when `mask_strings` is set, while keeping the character count and
/// newlines so positions still address the original source.
///
/// Template `${...}` expressions are blanked with the literal: a miss inside
/// a template expression, never a wrong hit. Regex-vs-division is decided by
/// the previous significant character (the usual heuristic).
fn mask_impl(src: &str, mask_strings: bool) -> String {
    let b: Vec<char> = src.chars().collect();
    let mut out = String::with_capacity(src.len());
    let mut i = 0;
    let mut prev: Option<char> = None;
    while i < b.len() {
        let c = b[i];
        if c == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' {
                out.push(' ');
                i += 1;
            }
        } else if c == '/' && i + 1 < b.len() && b[i + 1] == '*' {
            out.push(' ');
            out.push(' ');
            i += 2;
            while i < b.len() {
                if b[i] == '*' && i + 1 < b.len() && b[i + 1] == '/' {
                    out.push(' ');
                    out.push(' ');
                    i += 2;
                    break;
                }
                out.push(if b[i] == '\n' { '\n' } else { ' ' });
                i += 1;
            }
        } else if c == '\'' || c == '"' || c == '`' {
            let q = c;
            out.push(if mask_strings { ' ' } else { c });
            i += 1;
            while i < b.len() {
                if b[i] == '\\' && i + 1 < b.len() {
                    if mask_strings {
                        out.push(' ');
                        out.push(' ');
                    } else {
                        out.push(b[i]);
                        out.push(b[i + 1]);
                    }
                    i += 2;
                    continue;
                }
                if b[i] == q {
                    out.push(if mask_strings { ' ' } else { q });
                    i += 1;
                    break;
                }
                if mask_strings {
                    out.push(if b[i] == '\n' { '\n' } else { ' ' });
                } else {
                    out.push(b[i]);
                }
                i += 1;
            }
        } else if c == '/' && regex_can_start(prev) {
            // Scan the literal in both modes: a `//` inside a regex or a
            // character class must never be read as a comment.
            let start = i;
            i += 1;
            let mut in_class = false;
            while i < b.len() {
                if b[i] == '\\' && i + 1 < b.len() {
                    i += 2;
                    continue;
                }
                if b[i] == '\n' {
                    break;
                }
                if b[i] == '[' {
                    in_class = true;
                } else if b[i] == ']' {
                    in_class = false;
                } else if b[i] == '/' && !in_class {
                    i += 1;
                    break;
                }
                i += 1;
            }
            for &ch in &b[start..i] {
                if mask_strings {
                    out.push(if ch == '\n' { '\n' } else { ' ' });
                } else {
                    out.push(ch);
                }
            }
        } else {
            out.push(c);
            i += 1;
        }
        if !c.is_whitespace() {
            prev = Some(c);
        }
    }
    out
}

fn regex_can_start(prev: Option<char>) -> bool {
    prev.map(|p| "(,=:[!&|?{};+-*%<>~^".contains(p) || p == '\n')
        .unwrap_or(true)
}

/// Code only: comments, strings, templates and regex bodies are blanked.
fn mask_js(src: &str) -> String {
    mask_impl(src, true)
}

fn matching(m: &[char], open: usize) -> Option<usize> {
    let (o, c) = match m.get(open)? {
        '{' => ('{', '}'),
        '(' => ('(', ')'),
        '[' => ('[', ']'),
        _ => return None,
    };
    let mut depth = 0usize;
    for (i, ch) in m.iter().enumerate().skip(open) {
        if *ch == o {
            depth += 1;
        } else if *ch == c {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '$'
}

fn find_word(m: &[char], word: &str) -> Vec<usize> {
    let w: Vec<char> = word.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + w.len() <= m.len() {
        if m[i..i + w.len()] == w[..] {
            let before = i == 0 || !is_ident(m[i - 1]);
            let after = i + w.len() == m.len() || !is_ident(m[i + w.len()]);
            if before && after {
                out.push(i);
            }
            i += w.len();
        } else {
            i += 1;
        }
    }
    out
}

/// Like [`find_word`], but refuses a match preceded by a `.` as well.
/// `find_word` treats the dot as a non-identifier boundary, so
/// `other.sofuu.wasm()` would otherwise claim the `sofuu.wasm` surface.
/// Capability needles are dotted API prefixes; a property of some other
/// object is not that surface.
fn find_dotted_word(m: &[char], word: &str) -> Vec<usize> {
    let w: Vec<char> = word.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i + w.len() <= m.len() {
        if m[i..i + w.len()] == w[..] {
            let before = i == 0 || (!is_ident(m[i - 1]) && m[i - 1] != '.');
            let after = i + w.len() == m.len() || !is_ident(m[i + w.len()]);
            if before && after {
                out.push(i);
            }
            i += w.len();
        } else {
            i += 1;
        }
    }
    out
}

/// Does the masked source contain a call of `api` (written with its trailing
/// parenthesis, e.g. `"stat("`)? `find_word` alone cannot answer this: its
/// after-boundary would inspect the first argument of `stat(x)`, which is an
/// identifier, and reject the legitimate call. Match the identifier word and
/// then allow only whitespace before the opening paren.
fn has_call(m: &[char], api: &str) -> bool {
    let name = api.strip_suffix('(').unwrap_or(api);
    let n = name.chars().count();
    for pos in find_word(m, name) {
        let mut j = pos + n;
        while j < m.len() && m[j].is_whitespace() {
            j += 1;
        }
        if j < m.len() && m[j] == '(' {
            return true;
        }
    }
    false
}

fn line_col(chars: &[char], idx: usize) -> (usize, usize) {
    let mut line = 1;
    let mut col = 1;
    for &c in chars.iter().take(idx) {
        if c == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Empty catch blocks without an explanatory comment. The same rule as
/// scripts/check-js-swallow.py: silence is not a handler. A comment-only
/// body is the documented intentional shape and is allowed.
fn swallows(src: &str) -> Vec<(usize, usize)> {
    let masked = mask_js(src);
    let m: Vec<char> = masked.chars().collect();
    let r: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    for pos in find_word(&m, "catch") {
        let mut i = pos + "catch".len();
        while i < m.len() && m[i].is_whitespace() {
            i += 1;
        }
        if i < m.len() && m[i] == '(' {
            match matching(&m, i) {
                Some(close) => i = close + 1,
                None => continue,
            }
            while i < m.len() && m[i].is_whitespace() {
                i += 1;
            }
        }
        if i >= m.len() || m[i] != '{' {
            continue;
        }
        let Some(close) = matching(&m, i) else {
            continue;
        };
        let has_code = m[i + 1..close].iter().any(|c| !c.is_whitespace());
        if has_code {
            continue;
        }
        let raw_body: String = r[i + 1..close].iter().collect();
        if raw_body.trim().is_empty() {
            out.push(line_col(&r, pos));
        }
        // comment-only body: intentional, documented silence.
    }
    out
}

fn check_swallows(path: &str, code: &str, findings: &mut Vec<Finding>) {
    for (line, col) in swallows(code) {
        push(
            findings,
            Severity::Warn,
            false,
            "LINT_SWALLOW",
            "errors/empty-catch",
            path,
            line,
            col,
            "catch block silently ignores the error",
            "log it, rethrow it, or add a comment saying what is ignored and why nothing depends on it",
        );
    }
}

// ── The compiler gate (`sofuu compile --strict`) ───────────────

/// Rules that block a strict build instead of only warning. Everything else
/// the linter emits is heuristic hot-path advice and stays a recorded warning.
fn blocks_a_strict_build(code: &str) -> bool {
    matches!(
        code,
        "LINT_BUDGET"
            | "LINT_FETCH_TIMEOUT"
            | "LINT_ENV_FORWARD"
            | "LINT_UNBOUNDED_GROWTH"
            | "LINT_UNBOUNDED_LOOP"
    )
}

/// C2–C4 over ONE already-bundled source: the exact bytes that will be
/// compiled, so the compiler cannot be gated on a file the bundler later
/// rewrote. Reuses this module's scanner and `rt::policy::evaluate`; never a
/// second copy of either.
///
/// `require_policy` is false for `--no-policy` and `--dev`. Note that it only
/// relaxes the *closed-world* rule: unbounded loops, missing fetch timeouts,
/// unbounded growth and hardcoded credentials block either way.
pub fn audit_source(
    code: &str,
    entry_display: &str,
    policy: Option<&serde_json::Value>,
    require_policy: bool,
) -> crate::compiler_strict::Audit {
    use crate::compiler_strict::{Audit, Capability, Issue};

    /* The bundler's __r shim (PREAMBLE) names sofuu.kaze for ESM interop and
     * ships in every bundle. Scan the user-authored remainder only, or that
     * boilerplate would claim kaze.run for even a console.log program. */
    let code = code.strip_prefix(crate::bundler::PREAMBLE).unwrap_or(code);

    let mut audit = Audit::default();
    let caps = scan_caps(code);
    audit.caps = caps
        .iter()
        .map(|c| Capability {
            op: c.op.to_string(),
            target: c.target.clone(),
        })
        .collect();

    match policy {
        Some(p) => {
            for cap in &caps {
                let d = crate::rt::policy::evaluate(&cap.req, p);
                let decision = d.get("decision").and_then(|v| v.as_str()).unwrap_or("allow");
                let rule = d.get("rule").and_then(|v| v.as_str()).unwrap_or("");
                let reason = d.get("reason").and_then(|v| v.as_str()).unwrap_or("");
                let suffix = if reason.is_empty() {
                    format!("({rule})")
                } else {
                    format!("({rule}): {reason}")
                };
                match decision {
                    "deny" => audit.issues.push(Issue {
                        code: "E_STRICT_CAPABILITY".to_string(),
                        line: 1,
                        message: format!(
                            "{} {} is denied by the attached policy {suffix}",
                            cap.op, cap.target
                        ),
                        fatal: true,
                    }),
                    "ask" => audit.issues.push(Issue {
                        code: "E_STRICT_APPROVAL".to_string(),
                        line: 1,
                        message: format!(
                            "{} {} needs interactive approval {suffix} — a compiled agent runs headless and would fail closed at runtime",
                            cap.op, cap.target
                        ),
                        fatal: true,
                    }),
                    _ => {}
                }
            }
        }
        None if require_policy && !caps.is_empty() => {
            /* Name the requirement, not just the family: "net.fetch" alone
             * sends the operator looking for which host they forgot. */
            let mut unique: Vec<String> = Vec::new();
            for c in &caps {
                let label = if c.target.is_empty() {
                    c.op.to_string()
                } else {
                    format!("{}({})", c.op, c.target)
                };
                if !unique.contains(&label) {
                    unique.push(label);
                }
            }
            audit.issues.push(Issue {
                code: "E_STRICT_POLICY".to_string(),
                line: 1,
                message: format!(
                    "{entry_display} uses {} but no policy is attached — pass --policy <file>, \
                     --no-policy to opt out explicitly, or --dev for a prototype build",
                    unique.join(", ")
                ),
                fatal: true,
            });
        }
        None => {}
    }

    let mut traps: Vec<Finding> = Vec::new();
    check_budget_traps(entry_display, code, &mut traps);
    for f in traps {
        audit.issues.push(Issue {
            code: f.code.to_string(),
            line: f.line,
            message: f.message,
            fatal: blocks_a_strict_build(f.code),
        });
    }

    for (idx, line) in code.lines().enumerate() {
        if let Some(label) = credential_in_source_line(line) {
            audit.issues.push(Issue {
                code: "E_STRICT_SECRET".to_string(),
                line: idx + 1,
                message: format!(
                    "a hardcoded {label} appears in the bundle — read it from config/env at runtime"
                ),
                fatal: true,
            });
        }
    }

    /* Parity with sofuu lint: the same swallow and unresolved-import
     * findings are recorded in the manifest. Neither blocks a build
     * (see blocks_a_strict_build), exactly as they are warnings in lint. */
    let mut lint_findings: Vec<Finding> = Vec::new();
    check_swallows(entry_display, code, &mut lint_findings);
    check_imports(entry_display, code, &mut lint_findings);
    for f in lint_findings {
        audit.issues.push(Issue {
            code: f.code.to_string(),
            line: f.line,
            message: f.message,
            fatal: blocks_a_strict_build(f.code),
        });
    }

    audit
}

// ── Kaze compiler gate ─────────────────────────────────────────

/// The capability family a needs entry resolves to — the same rule the
/// runtime gate applies (domains::robotics::hardware::authorise). An
/// mcp("name") / plugin("name") declaration names the family itself.
fn kaze_need_family(need: &str) -> String {
    for prefix in ["mcp(", "plugin("] {
        if let Some(rest) = need.strip_prefix(prefix) {
            return rest
                .trim_end_matches(')')
                .trim_matches('"')
                .trim()
                .to_string();
        }
    }
    crate::sfs::caps::family_of(need).to_string()
}

/// Mirror hardware::authorise's policy rules for one declared Kaze family.
/// Returns (issue code, message) when the attached policy does not authorise
/// it. The runtime gate requires a tools allow/deny section: the evaluator's
/// default-allow must not make an unrelated policy look like a Kaze grant.
fn kaze_policy_denial(policy: &serde_json::Value, family: &str) -> Option<(&'static str, String)> {
    let tool = format!("kaze.{family}.*");
    let has_tool_rules = policy
        .get("tools")
        .and_then(serde_json::Value::as_object)
        .is_some_and(|t| t.contains_key("allow") || t.contains_key("deny"));
    if !has_tool_rules {
        return Some((
            "E_STRICT_CAPABILITY",
            format!("policy needs tools.allow or tools.deny for {tool}"),
        ));
    }
    if policy
        .pointer("/tools/allow")
        .and_then(serde_json::Value::as_array)
        .is_some_and(Vec::is_empty)
    {
        return Some((
            "E_STRICT_CAPABILITY",
            format!("tools.allow is empty: {tool} not authorized"),
        ));
    }
    let decision = crate::rt::policy::evaluate(
        &serde_json::json!({"op": "tool.run", "tool": tool}),
        policy,
    );
    match decision
        .get("decision")
        .and_then(|v| v.as_str())
        .unwrap_or("deny")
    {
        "allow" => None,
        "ask" => Some((
            "E_STRICT_APPROVAL",
            format!("{tool} needs interactive approval; compiled agents run headless"),
        )),
        _ => {
            let rule = decision.get("rule").and_then(|v| v.as_str()).unwrap_or("");
            let reason = decision
                .get("reason")
                .and_then(|v| v.as_str())
                .unwrap_or("the policy denies it");
            Some((
                "E_STRICT_CAPABILITY",
                format!("{tool} denied by policy ({rule}): {reason}"),
            ))
        }
    }
}

/// The strict gate for a .kaze entry.
///
/// The generated JS bootstrap is the runtime's own loader: it reads
/// --policy / --config with sofuu.fs and parses the 12-factor argument
/// surface. Scanning that loader reported filesystem access the script never
/// asked for. A Kaze program declares what it needs in needs: — that
/// declaration is the embedded policy. This audits the declaration against an
/// attached policy when there is one, and reuses check_kaze's native
/// diagnostics for syntax, secrets, endpoints and literal parameter defaults.
///
/// `_require_policy` is accepted only for signature symmetry with
/// [`audit_source`] and is deliberately ignored. Kaze has no closed-world
/// capability requirement independent of `needs:`: the declaration is the
/// policy the program carries, so a bare `.kaze` entry passes the strict
/// gate without `--policy`. When a policy is attached it must still cover
/// every declared family (deny → `E_STRICT_CAPABILITY`, ask →
/// `E_STRICT_APPROVAL`). Requiring an external policy here would reject every
/// self-contained Kaze agent.
pub fn audit_kaze_source(
    code: &str,
    entry_display: &str,
    policy: Option<&serde_json::Value>,
    _require_policy: bool,
) -> crate::compiler_strict::Audit {
    use crate::compiler_strict::{Audit, Capability, Issue};

    let mut audit = Audit::default();
    let prepared = crate::domains::kaze::prepare(code, entry_display);
    let mut findings = Vec::new();
    check_kaze_result(entry_display, code, prepared.as_ref().err(), &mut findings);
    for f in findings {
        /* Same rule as a JS audit: error-level findings block, warnings are
         * recorded in the manifest. A literal parameter default is promoted
         * to a schema error: 12-factor binding can only address a signature
         * that is a schema, not a baked-in value. */
        let (code, fatal) = match f.code {
            "LINT_KAZE_PARSE" => ("E_STRICT_KAZE_PARSE", true),
            "LINT_KAZE_SECRET" => ("E_STRICT_KAZE_SECRET", true),
            "LINT_KAZE_PARAM_DEFAULT" => ("E_STRICT_KAZE_PARAM_SCHEMA", true),
            other => (other, false),
        };
        audit.issues.push(Issue {
            code: code.to_string(),
            line: f.line,
            message: f.message,
            fatal,
        });
    }

    let Ok(prepared) = prepared else {
        return audit;
    };

    /* 12-factor schema: --arg, AGENT_<PARAM> and agent.config.json all
     * address a routine parameter by name. The compiled loader lower-cases
     * AGENT_* names, so an upper-case parameter is unreachable through the
     * env tier. Require lower_snake_case. */
    for item in &prepared.items {
        for param in &item.params {
            let ok = param
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_lowercase() || c == '_')
                && param
                    .chars()
                    .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
            if !ok {
                audit.issues.push(Issue {
                    code: "E_STRICT_KAZE_PARAM_SCHEMA".to_string(),
                    line: item.line.max(1) as usize,
                    message: format!(
                        "routine '{}' parameter '{}' must be lower_snake_case: AGENT_<PARAM> is lower-cased and cannot bind it",
                        item.name, param
                    ),
                    fatal: true,
                });
            }
        }
    }

    /* needs: is the policy the script carries. With no external policy the
     * declaration itself authorises those families — that is the Kaze
     * capability model. An attached policy must still cover every declared
     * family using the runtime gate's own rules. */
    let mut seen = std::collections::HashSet::new();
    for need in &prepared.needs {
        let family = kaze_need_family(need);
        if family.is_empty() {
            continue;
        }
        let target = format!("kaze.{family}.*");
        if !seen.insert(target.clone()) {
            continue;
        }
        audit.caps.push(Capability {
            op: "tool.run".to_string(),
            target: target.clone(),
        });
        let Some(policy) = policy else { continue };
        if let Some((code, message)) = kaze_policy_denial(policy, &family) {
            audit.issues.push(Issue {
                code: code.to_string(),
                line: 1,
                message,
                fatal: true,
            });
        }
    }

    audit
}

// ── Capability requirements ────────────────────────────────────

struct CapReq {
    op: &'static str,
    target: String,
    req: serde_json::Value,
}

/// Comments only: URLs live inside strings, so they must stay visible while
/// a URL in a comment is not a requirement.
fn strip_comments_keep_strings(src: &str) -> String {
    mask_impl(src, false)
}

fn scan_caps(src: &str) -> Vec<CapReq> {
    let s = mask_js(src);
    let visible = strip_comments_keep_strings(src);
    let mut out: Vec<CapReq> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    let mut add = |op: &'static str, target: String, req: serde_json::Value, out: &mut Vec<CapReq>| {
        if seen.insert((op, target.clone())) {
            out.push(CapReq { op, target, req });
        }
    };

    // URLs name their host even when the runtime call is indirect.
    for (op, needle) in [("net.fetch", "http://"), ("net.fetch", "https://")] {
        let mut at = 0;
        while let Some(rel) = visible[at..].find(needle) {
            let start = at + rel;
            let tail = &visible[start + needle.len()..];
            let end = tail
                .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '`' | ')' | ']' | '}' | ',' | ';'))
                .unwrap_or(tail.len());
            let host = tail[..end].split('/').next().unwrap_or("");
            if !host.is_empty() {
                add(op, host.to_string(), serde_json::json!({"op": op, "host": host}), &mut out);
            }
            at = start + needle.len();
        }
    }
    let schars: Vec<char> = s.chars().collect();
    if !find_word(&schars, "fetch").is_empty() && !out.iter().any(|c| c.op == "net.fetch") {
        add("net.fetch", "<dynamic>".into(), serde_json::json!({"op":"net.fetch","host":"<dynamic>"}), &mut out);
    }

    let reads = [
        "readFile(", "readFileSync(", "readdir(", "readdirSync(", "stat(", "statSync(", "exists(", "existsSync(",
    ];
    let writes = [
        "writeFile(", "writeFileSync(", "appendFile(", "appendFileSync(", "mkdir(", "mkdirSync(",
        "rm(", "rmSync(", "unlink(", "unlinkSync(", "rename(", "copyFile(",
    ];
    for (apis, op) in [(reads.as_slice(), "fs.read"), (writes.as_slice(), "fs.write")] {
        for api in apis {
            /* Boundary-aware: raw `.contains("rm(")` matched confirm(),
             * transform() and inform(); `.contains("stat(")` matched
             * my_stat(). Require the method word on an identifier boundary
             * and a following call parenthesis. */
            if has_call(&schars, api) {
                add(op, "<script>".into(), serde_json::json!({"op": op, "path": "<script>"}), &mut out);
            }
        }
    }
    /* Boundary-aware surface detection: a bare substring test flagged
     * my_wasm_note and gui.open. A dotted API prefix must start and end on
     * an identifier boundary (sofuu.wasm.invoke matches, mysofuu.wasmX does
     * not). */
    let mchars: Vec<char> = s.chars().collect();
    let vchars: Vec<char> = visible.chars().collect();
    for (needle, op, target) in [
        ("sofuu.wasm", "wasm.invoke", "<wasm>"),
        ("sofuu.ui", "ui.render", "<ui>"),
        ("sofuu.mcp", "mcp.call", "<mcp>"),
        ("sofuu.spawn", "shell.spawn", "<spawn>"),
        ("sofuu.exec", "shell.spawn", "<exec>"),
        ("sofuu.ai", "ai.invoke", "<ai>"),
        ("sofuu.kaze", "kaze.run", "<kaze>"),
        ("sofuu.memory", "memory.open", "<memory>"),
        ("memory.open", "memory.open", "<memory>"),
        ("sofuu.agent", "agent.run", "<agent>"),
        ("sofuu.rlm", "rlm.query", "<rlm>"),
        ("sofuu.drone", "drone.run", "<drone>"),
    ] {
        if !find_dotted_word(&mchars, needle).is_empty() {
            add(op, target.into(), serde_json::json!({"op": op}), &mut out);
        }
    }
    /* Import specifiers live inside strings, which mask_js blanks: scan the
     * comments-only view so require('child_process') and its friends count. */
    for (needle, op, target) in [
        ("child_process", "shell.spawn", "<child_process>"),
        ("execSync", "shell.spawn", "<execSync>"),
        ("execFileSync", "shell.spawn", "<execFileSync>"),
    ] {
        if !find_word(&vchars, needle).is_empty() {
            add(op, target.into(), serde_json::json!({"op": op}), &mut out);
        }
    }
    out
}

fn check_capabilities(
    path: &str,
    code: &str,
    policy: Option<&serde_json::Value>,
    findings: &mut Vec<Finding>,
) {
    let Some(policy) = policy else {
        return;
    };
    for cap in scan_caps(code) {
        let d = crate::rt::policy::evaluate(&cap.req, policy);
        let decision = d.get("decision").and_then(|v| v.as_str()).unwrap_or("allow");
        let rule = d.get("rule").and_then(|v| v.as_str()).unwrap_or("");
        let reason = d.get("reason").and_then(|v| v.as_str()).unwrap_or("");
        match decision {
            "deny" => push(
                findings,
                Severity::Error,
                false,
                "LINT_CAPABILITY",
                "policy/capability",
                path,
                1,
                1,
                format!("{} {} is denied by the policy ({rule}){}{reason}", cap.op, cap.target,
                    if reason.is_empty() { "" } else { ": " }),
                "grant it in the policy or remove the requirement (sofuu policy check <file> shows the same audit)",
            ),
            "ask" => push(
                findings,
                Severity::Warn,
                false,
                "LINT_CAPABILITY_APPROVAL",
                "policy/approval",
                path,
                1,
                1,
                format!("{} {} requires interactive approval ({rule})", cap.op, cap.target),
                "headless runs fail closed on an `ask`; make the requirement explicitly allowed or denied",
            ),
            _ => {}
        }
    }
}

// ── Budget & latency traps ─────────────────────────────────────

fn check_budget_traps(path: &str, code: &str, findings: &mut Vec<Finding>) {
    let masked = mask_js(code);
    let m: Vec<char> = masked.chars().collect();
    let r: Vec<char> = code.chars().collect();

    // 1. agent definitions without finite budgets.
    for pos in find_word(&m, "define") {
        // only `agent.define`
        let before: String = r[pos.saturating_sub(10)..pos].iter().collect();
        if !before.trim_end().ends_with("agent.") {
            continue;
        }
        let mut i = pos + "define".len();
        while i < m.len() && m[i].is_whitespace() {
            i += 1;
        }
        if i < m.len() && m[i] == '(' {
            i += 1;
            while i < m.len() && m[i].is_whitespace() {
                i += 1;
            }
        }
        if i >= m.len() || m[i] != '{' {
            continue;
        }
        let Some(close) = matching(&m, i) else {
            continue;
        };
        let body: String = r[i..close].iter().collect();
        let mut missing = Vec::new();
        for key in ["maxSteps", "maxWallMs", "maxTokens"] {
            if !body.contains(key) {
                missing.push(key);
            }
        }
        if !missing.is_empty() && !body.contains("budget") {
            let (line, col) = line_col(&r, pos);
            push(
                findings,
                Severity::Warn,
                false,
                "LINT_BUDGET",
                "budgets/finite",
                path,
                line,
                col,
                format!("agent.define has no finite {} (and no budget object)", missing.join("/")),
                "a loop without a step/wall/token ceiling can run forever; set maxSteps and maxWallMs (maxTokens for model calls)",
            );
        }
    }

    // 2. fetch without a timeout / abort signal / body cap.
    for pos in find_word(&m, "fetch") {
        let mut i = pos + "fetch".len();
        while i < m.len() && m[i].is_whitespace() {
            i += 1;
        }
        if i >= m.len() || m[i] != '(' {
            continue;
        }
        let Some(close) = matching(&m, i) else {
            continue;
        };
        let args: String = r[i + 1..close].iter().collect();
        if !args.contains("timeout")
            && !args.contains("signal")
            && !args.contains("AbortSignal")
            && !args.contains("maxBodyBytes")
        {
            let (line, col) = line_col(&r, pos);
            push(
                findings,
                Severity::Warn,
                false,
                "LINT_FETCH_TIMEOUT",
                "net/timeout",
                path,
                line,
                col,
                "fetch() has no timeout, abort signal or body cap",
                "pass { timeout, maxBodyBytes } (or an AbortSignal) so a stalled peer cannot wedge the turn",
            );
        }
    }

    // 3. raw environment forwarding to a child process.
    for needle in ["...process.env", "env: process.env", "environment: process.env"] {
        if let Some(pos) = code.find(needle) {
            let (line, _) = line_col(&r, code[..pos].chars().count());
            push(
                findings,
                Severity::Warn,
                false,
                "LINT_ENV_FORWARD",
                "secrets/env-forward",
                path,
                line,
                1,
                format!("child process receives the whole environment ('{needle}')"),
                "forward only the variables the child needs; the full env carries credentials",
            );
        }
    }

    // 4. unbounded growth: push inside an unbounded loop.
    type Unbounded = fn(&str) -> bool;
    let rules: [(&str, Unbounded); 2] = [("while", |body: &str| {
        let b = body.trim();
        b == "true" || b == "1"
    }), ("for", |body: &str| {
        let b = body.replace(' ', "");
        b == ";;" || b == ";"
    })];
    for (kw, unbounded) in rules {
        for pos in find_word(&m, kw) {
            let mut i = pos + kw.len();
            while i < m.len() && m[i].is_whitespace() {
                i += 1;
            }
            if i >= m.len() || m[i] != '(' {
                continue;
            }
            let Some(cond_close) = matching(&m, i) else {
                continue;
            };
            let cond: String = m[i + 1..cond_close].iter().collect();
            if !unbounded(&cond) {
                continue;
            }
            let mut j = cond_close + 1;
            while j < m.len() && m[j].is_whitespace() {
                j += 1;
            }
            if j >= m.len() || m[j] != '{' {
                continue;
            }
            let Some(body_close) = matching(&m, j) else {
                continue;
            };
            let body: String = m[j + 1..body_close].iter().collect();
            if body.contains(".push(") || body.contains(".unshift(") {
                let (line, col) = line_col(&r, pos);
                push(
                    findings,
                    Severity::Warn,
                    false,
                    "LINT_UNBOUNDED_GROWTH",
                    "memory/unbounded",
                    path,
                    line,
                    col,
                    format!("{kw} loop is unbounded and grows a collection"),
                    "cap the loop or the collection (a runaway loop is an OOM, not a hang)",
                );
            }
            if !body.contains("break") && !body.contains("return") && !body.contains("throw") {
                let (line, col) = line_col(&r, pos);
                push(
                    findings,
                    Severity::Warn,
                    false,
                    "LINT_UNBOUNDED_LOOP",
                    "budgets/loop",
                    path,
                    line,
                    col,
                    format!("{kw} loop is unbounded and has no break/return/throw"),
                    "give the loop a finite condition (or a break) so the turn can end",
                );
            }
        }
    }

    // 5/6. hot-path traps in long-lived entry points.
    let long_lived = path.ends_with("serve.js")
        || path.ends_with("chat.js")
        || path.contains("daemon")
        || code.contains("createServer(");
    if long_lived {
        let mut depth = 0i32;
        let mut line_start = 0usize;
        for (i, c) in m.iter().enumerate() {
            if *c == '\n' || i + 1 == m.len() {
                let end = i;
                let raw_line: String = r[line_start..end].iter().collect();
                let code_line: String = m[line_start..end].iter().collect();
                let t = code_line.trim_start();
                if depth == 0
                    && !t.starts_with("await")
                    && !t.starts_with("const")
                    && !t.starts_with("let")
                    && !t.starts_with("var")
                    && !t.starts_with("return")
                    && !t.starts_with("//")
                    && (t.starts_with("fetch(") || t.starts_with("Promise.") || t.contains(".then("))
                {
                    let (line, col) = line_col(&r, line_start + (raw_line.len() - raw_line.trim_start().len()));
                    push(
                        findings,
                        Severity::Warn,
                        false,
                        "LINT_FLOATING_PROMISE",
                        "async/floating",
                        path,
                        line,
                        col,
                        "top-level promise is not awaited or handled",
                        "await it, return it, or attach .catch(); a floating rejection in a long-lived entry point is lost",
                    );
                }
                if depth > 0 && (code_line.contains("writeFileSync(") || code_line.contains(".flush()")) {
                    let (line, col) = line_col(&r, line_start);
                    push(
                        findings,
                        Severity::Warn,
                        false,
                        "LINT_SYNC_IO_HOT_PATH",
                        "io/sync-hot-path",
                        path,
                        line,
                        col,
                        "synchronous I/O inside a long-lived request/turn path",
                        "use the async API (await sofuu.fs.*) so one slow disk cannot stall every turn",
                    );
                }
                line_start = i + 1;
            }
            match *c {
                '{' => depth += 1,
                '}' => depth = (depth - 1).max(0),
                _ => {}
            }
        }
    }
}

// ── Kaze ──────────────────────────────────────────────────────

fn check_kaze(path: &str, code: &str, findings: &mut Vec<Finding>) {
    let prepared = crate::domains::kaze::prepare_file(path);
    check_kaze_result(path, code, prepared.as_ref().err(), findings);
}

/// The Kaze findings for one source, given the result of its single
/// `prepare` call. Shared so `audit_kaze_source` never re-reads the file
/// from disk (the compiler audits exactly the bytes it read).
fn check_kaze_result(
    path: &str,
    code: &str,
    prepare_error: Option<&crate::domains::kaze::KazeError>,
    findings: &mut Vec<Finding>,
) {
    if let Some(e) = prepare_error {
        push(
            findings,
            Severity::Error,
            false,
            "LINT_KAZE_PARSE",
            "kaze/check",
            path,
            1,
            1,
            format!("{}: {}", e.code, e.message),
            "sofuu script check <file> renders the same diagnostic with source context",
        );
    }

    for (line_no, line) in code.lines().enumerate() {
        if let Some(kind) = secret_in_line(line) {
            push(
                findings,
                Severity::Error,
                false,
                "LINT_KAZE_SECRET",
                "secrets/literal",
                path,
                line_no + 1,
                1,
                format!("{kind} literal in Kaze source"),
                "read the secret from the environment or a policy-gated secret store",
            );
        }
        if line.contains("http://") || line.contains("https://") {
            push(
                findings,
                Severity::Warn,
                false,
                "LINT_KAZE_ENDPOINT",
                "config/12-factor",
                path,
                line_no + 1,
                1,
                "hardcoded external endpoint",
                "12-factor configuration belongs in --arg, AGENT_*/SOFUU_* env or agent.config.json, not in the routine",
            );
        }
        // A routine parameter defaulting to a literal bakes configuration
        // into code; the 12-factor hierarchy (CLI > env > config > signature)
        // only works when the signature is a schema, not a value.
        let t = line.trim_start();
        if (t.starts_with("action ") || t.starts_with("routine ")) && t.contains('(') {
            for part in t.split('(').nth(1).unwrap_or("").trim_end_matches("):").split(',') {
                let p = part.trim();
                if p.contains('=') {
                    let value = p.split('=').nth(1).unwrap_or("").trim();
                    if value.starts_with('"') || value.starts_with('\'') || value.starts_with("http") || value.parse::<f64>().is_ok() {
                        push(
                            findings,
                            Severity::Warn,
                            false,
                            "LINT_KAZE_PARAM_DEFAULT",
                            "config/12-factor",
                            path,
                            line_no + 1,
                            1,
                            format!("routine parameter '{p}' defaults to a literal"),
                            "declare the parameter and resolve it from --arg / env / agent.config.json",
                        );
                    }
                }
            }
        }
    }
}

/// A credential that is actually a credential.
///
/// `secret_in_line` matches a bare marker because it only ever sees a Kaze
/// signature or one config line. Over a whole bundle that would flag
/// `task-list` as an OpenAI key, so a marker here must also be followed by a
/// plausible secret body (and `sk-` must not be the tail of an identifier).
fn credential_in_source_line(line: &str) -> Option<&'static str> {
    const MARKERS: &[(&str, usize, &str)] = &[
        ("sk-", 16, "API key"),
        ("ghp_", 20, "GitHub token"),
        ("AKIA", 16, "AWS access key"),
        ("xoxb-", 10, "Slack token"),
        ("AIza", 20, "Google API key"),
    ];
    if line.contains("BEGIN PRIVATE KEY") || line.contains("BEGIN RSA PRIVATE KEY") {
        return Some("private key");
    }
    let bytes = line.as_bytes();
    for (needle, min_body, kind) in MARKERS {
        let mut from = 0usize;
        while let Some(rel) = line[from..].find(needle) {
            let at = from + rel;
            from = at + needle.len();
            let glued = at > 0 && (bytes[at - 1].is_ascii_alphanumeric() || bytes[at - 1] == b'_');
            let body = &line[at + needle.len()..];
            let run = body
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
                .count();
            if !glued && run >= *min_body {
                return Some(kind);
            }
        }
    }
    None
}

fn secret_in_line(line: &str) -> Option<&'static str> {
    const MARKERS: &[(&str, &str)] = &[
        ("BEGIN PRIVATE KEY", "private key"),
        ("BEGIN RSA PRIVATE KEY", "private key"),
        ("sk-", "API key"),
        ("AKIA", "AWS access key"),
        ("ghp_", "GitHub token"),
        ("xoxb-", "Slack token"),
        ("AIza", "Google API key"),
    ];
    for (needle, kind) in MARKERS {
        if line.contains(needle) {
            return Some(kind);
        }
    }
    None
}

// ── Plugins ──────────────────────────────────────────────────

fn check_plugin_static(path: &str, code: &str, findings: &mut Vec<Finding>) {
    if !code.contains("export default") && !code.contains("module.exports") {
        push(
            findings,
            Severity::Error,
            false,
            "LINT_PLUGIN_EXPORT",
            "plugin/export",
            path,
            1,
            1,
            "plugin has no default export",
            "export default defineTool(...) / defineProvider(...) / ...",
        );
    }
    const DEFINES: &[&str] = &[
        "defineTool", "defineProvider", "defineWasmTool", "defineVectorStore",
        "defineStorage", "defineService", "defineAgent",
    ];
    if !DEFINES.iter().any(|d| code.contains(d)) {
        push(
            findings,
            Severity::Error,
            false,
            "LINT_PLUGIN_SHAPE",
            "plugin/define",
            path,
            1,
            1,
            format!("plugin does not call any known constructor ({})", DEFINES.join(", ")),
            "a plugin must register through one of the define* constructors",
        );
    }
    if code.contains("defineTool") && !code.contains("schema") {
        push(
            findings,
            Severity::Warn,
            false,
            "LINT_PLUGIN_SCHEMA",
            "plugin/schema",
            path,
            1,
            1,
            "defineTool has no input schema",
            "declare the microZod schema so arguments are validated before the handler runs",
        );
    }
    if !code.contains("permissions") && !code.contains("defineProvider") && !code.contains("defineStorage") {
        push(
            findings,
            Severity::Warn,
            false,
            "LINT_PLUGIN_PERMISSIONS",
            "plugin/permissions",
            path,
            1,
            1,
            "plugin declares no permission boundary",
            "state the fs/net/shell permissions the plugin needs; the default is none",
        );
    }
}

/// Reuse the shipped `sofuu plugin validate` logic (schema, export shape,
/// 5-shield permissions). It runs in a child process so its printed report
/// can never corrupt lint's own stdout (especially `--json`), and so a plugin
/// that crashes the engine cannot take the linter down with it.
fn check_plugin_runtime(path: &str, findings: &mut Vec<Finding>) {
    if !Path::new(path).is_file() {
        return;
    }
    let Ok(exe) = std::env::current_exe() else { return };
    let out = match std::process::Command::new(exe)
        .args(["plugin", "validate", path])
        .stdin(std::process::Stdio::null())
        .output()
    {
        Ok(o) => o,
        Err(_) => return,
    };
    if out.status.success() {
        return;
    }
    let mut text = String::from_utf8_lossy(&out.stderr).trim().to_string();
    if text.is_empty() {
        text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    }
    let text: String = text.lines().take(4).collect::<Vec<_>>().join(" / ");
    push(
        findings,
        Severity::Error,
        false,
        "LINT_PLUGIN_INVALID",
        "plugin/validate",
        path,
        1,
        1,
        format!("plugin validate failed: {text}"),
        "sofuu plugin validate <file> shows the full report",
    );
}

// ── Config & manifests ──────────────────────────────────────

fn check_config(kind: ConfigKind, path: &Path, display: &str, findings: &mut Vec<Finding>) {
    let Some(text) = read_text(path, display, findings) else {
        return;
    };
    let value: serde_json::Value = match serde_json::from_str(&text) {
        Ok(v) => v,
        Err(e) => {
            push(
                findings,
                Severity::Error,
                false,
                "LINT_JSON",
                "json/parse",
                display,
                e.line(),
                e.column(),
                e.to_string(),
                "fix the JSON; every consumer of this file would refuse it",
            );
            return;
        }
    };
    scan_json_secrets(&value, display, "", findings);
    match kind {
        ConfigKind::Policy => check_policy_doc(path, display, &value, findings),
        ConfigKind::Channels => {
            if let Err(e) = crate::channel_config::load_channels_file(path) {
                push(
                    findings,
                    Severity::Error,
                    false,
                    "LINT_CONFIG_SCHEMA",
                    "channels/schema",
                    display,
                    1,
                    1,
                    e,
                    "the gateway refuses this file too; fix the schema",
                );
            }
        }
        ConfigKind::Package => {
            if !value.is_object() {
                push(
                    findings,
                    Severity::Error,
                    false,
                    "LINT_CONFIG_SCHEMA",
                    "package/schema",
                    display,
                    1,
                    1,
                    "package.json must be a JSON object",
                    "npm and the runtime both require an object",
                );
            } else {
                for key in ["name", "version"] {
                    if value.get(key).and_then(|v| v.as_str()).is_none() {
                        push(
                            findings,
                            Severity::Warn,
                            false,
                            "LINT_CONFIG_SCHEMA",
                            "package/schema",
                            display,
                            1,
                            1,
                            format!("package.json has no string '{key}'"),
                            "npm tooling and the installer read both fields",
                        );
                    }
                }
            }
        }
    }
}

fn check_generic_json(display: &str, code: &str, findings: &mut Vec<Finding>) {
    match serde_json::from_str::<serde_json::Value>(code) {
        Ok(v) => scan_json_secrets(&v, display, "", findings),
        Err(e) => push(
            findings,
            Severity::Error,
            false,
            "LINT_JSON",
            "json/parse",
            display,
            e.line(),
            e.column(),
            e.to_string(),
            "fix the JSON",
        ),
    }
}

fn check_policy_doc(path: &Path, display: &str, value: &serde_json::Value, findings: &mut Vec<Finding>) {
    match crate::rt::policy::layered_policy_from_paths(Some(path.to_path_buf()), None) {
        Ok(_) => {}
        Err(e) => {
            push(
                findings,
                Severity::Error,
                false,
                "LINT_CONFIG_SCHEMA",
                "policy/schema",
                display,
                1,
                1,
                e,
                "the evaluator refuses this document; sofuu policy check reports the same error",
            );
            return;
        }
    }
    // Wildcards: one trailing '*' over a non-empty prefix. Anything else is a
    // pattern the matcher cannot honor, i.e. a rule that silently never fires.
    fn walk_lists(v: &serde_json::Value, path: &mut Vec<String>, hits: &mut Vec<String>) {
        match v {
            serde_json::Value::Object(map) => {
                for (k, child) in map {
                    path.push(k.clone());
                    walk_lists(child, path, hits);
                    path.pop();
                }
            }
            serde_json::Value::Array(items) => {
                let key = path.last().map(String::as_str).unwrap_or("");
                if key == "allow" || key == "deny" {
                    for it in items {
                        if let Some(s) = it.as_str() {
                            if s.contains('*') {
                                let ok = s.ends_with('*')
                                    && !s.trim_end_matches('*').contains('*')
                                    && !s.trim_end_matches('*').is_empty();
                                if !ok {
                                    hits.push(format!("{}: '{s}'", path.join(".")));
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    let mut hits = Vec::new();
    walk_lists(value, &mut Vec::new(), &mut hits);
    for h in hits {
        push(
            findings,
            Severity::Warn,
            false,
            "LINT_POLICY_WILDCARD",
            "policy/wildcard",
            display,
            1,
            1,
            format!("unusable wildcard pattern {h}"),
            "only a single trailing '*' over a non-empty prefix is matched, e.g. 'kaze.log.*'",
        );
    }
    // An empty allowlist permits nothing, so every deny entry below it is
    // unreachable: the operator thinks they are denying something that was
    // already impossible, and a typo in `allow` hides behind the deny list.
    let empty_allow = value
        .get("tools")
        .and_then(|t| t.get("allow"))
        .and_then(|a| a.as_array())
        .map(|a| a.is_empty())
        .unwrap_or(false);
    let has_deny = value
        .get("tools")
        .and_then(|t| t.get("deny"))
        .and_then(|a| a.as_array())
        .map(|a| !a.is_empty())
        .unwrap_or(false);
    if empty_allow && has_deny {
        push(
            findings,
            Severity::Warn,
            false,
            "LINT_POLICY_UNREACHABLE",
            "policy/unreachable",
            display,
            1,
            1,
            "tools.allow is empty, so every tools.deny rule is unreachable",
            "an empty allowlist permits nothing; did you mean to list the allowed tools?",
        );
    }
}

fn is_secret_key(key: &str) -> bool {
    let k = key.to_ascii_lowercase();
    ["token", "secret", "password", "api_key", "apikey", "private_key", "access_key"]
        .iter()
        .any(|needle| k.contains(needle))
}

fn scan_json_secrets(v: &serde_json::Value, display: &str, path: &str, findings: &mut Vec<Finding>) {
    match v {
        serde_json::Value::Object(map) => {
            for (k, child) in map {
                let child_path = if path.is_empty() { k.clone() } else { format!("{path}.{k}") };
                if is_secret_key(k) {
                    if let Some(s) = child.as_str() {
                        let t = s.trim();
                        let indirect = t.is_empty()
                            || t.starts_with("env:")
                            || t.starts_with("${")
                            || t == "none"
                            || t == "null"
                            || t.starts_with("secret:");
                        if !indirect {
                            push(
                                findings,
                                Severity::Warn,
                                false,
                                "LINT_SECRET_LEAK",
                                "secrets/literal",
                                display,
                                1,
                                1,
                                format!("'{child_path}' carries a literal secret"),
                                "use env:VAR or the secret store; a committed literal is a leaked credential",
                            );
                        }
                    }
                }
                scan_json_secrets(child, display, &child_path, findings);
            }
        }
        serde_json::Value::Array(items) => {
            for it in items {
                scan_json_secrets(it, display, path, findings);
            }
        }
        _ => {}
    }
}

#[cfg(has_qtsq)]
fn check_brain(path: &str, findings: &mut Vec<Finding>) {
    if !Path::new(path).exists() {
        push(
            findings,
            Severity::Error,
            false,
            "LINT_BRAIN",
            "brain/read",
            path,
            1,
            1,
            "brain path does not exist",
            "pass a real .qtsq brain store",
        );
        return;
    }
    // SAFETY: read_manifest only reads the manifest stream from the store.
    let manifest = unsafe { crate::rt::brain_store::read_manifest(path) };
    let Some(m) = manifest else {
        push(
            findings,
            Severity::Warn,
            true,
            "LINT_BRAIN",
            "brain/manifest",
            path,
            1,
            1,
            "no segmented manifest found (legacy flat container or unreadable)",
            "sofuu brain verify <path> performs the full integrity scrub",
        );
        return;
    };
    let dim = m
        .embedding
        .get("dimension")
        .or_else(|| m.embedding.get("dim"))
        .or_else(|| m.embedding.get("dimensions"))
        .and_then(|v| v.as_u64());
    match dim {
        Some(768) => {}
        Some(d) => push(
            findings,
            Severity::Warn,
            false,
            "LINT_BRAIN",
            "brain/dimension",
            path,
            1,
            1,
            format!("brain dimension is {d}, but the runtime's default embedding space is 768"),
            "records written with another embedder will not recall meaningfully; re-embed or open with a matching space",
        ),
        None => push(
            findings,
            Severity::Warn,
            false,
            "LINT_BRAIN",
            "brain/dimension",
            path,
            1,
            1,
            "manifest carries no embedding dimension",
            "an old or foreign manifest; verify it before wiring it into an agent",
        ),
    }
    let dir = crate::rt::brain_store::segments_dir(path);
    for seg in &m.segments {
        let p = Path::new(&dir).join(&seg.file);
        if !p.exists() {
            push(
                findings,
                Severity::Error,
                false,
                "LINT_BRAIN",
                "brain/segment",
                path,
                1,
                1,
                format!("manifest references a missing segment '{}'", seg.file),
                "sofuu brain repair <path> quarantines torn segments and restores verified records",
            );
        }
    }
}

// ── Report ───────────────────────────────────────────────────

fn emit(mut findings: Vec<Finding>, json: bool, strict: bool, files: usize) -> i32 {
    // The key is total and unique per diagnostic, so stability buys nothing
    // and the merge-sort machinery is dead weight in the binary.
    findings.sort_unstable_by(|a, b| {
        (a.file.as_str(), a.line, a.col, a.code)
            .cmp(&(b.file.as_str(), b.line, b.col, b.code))
    });
    let errors = findings.iter().filter(|f| f.severity == Severity::Error).count();
    let warnings = findings.iter().filter(|f| f.severity == Severity::Warn && !f.blocked).count();
    let blocked = findings.iter().filter(|f| f.blocked).count();

    if json {
        let arr: Vec<serde_json::Value> = findings
            .iter()
            .map(|f| {
                serde_json::json!({
                    "severity": f.severity.as_str(),
                    "blocked": f.blocked,
                    "code": f.code,
                    "rule": f.rule,
                    "file": f.file,
                    "line": f.line,
                    "column": f.col,
                    "message": f.message,
                    "hint": f.hint,
                })
            })
            .collect();
        let report = serde_json::json!({
            "ok": errors == 0 && warnings == 0 && blocked == 0,
            "tool": "sofuu lint",
            "version": 1,
            "summary": {
                "files": files,
                "errors": errors,
                "warnings": warnings,
                "blocked": blocked,
                "strict": strict,
            },
            "findings": arr,
        });
        println!("{}", serde_json::to_string_pretty(&report).unwrap_or_else(|_| "{}".into()));
    } else {
        let mut last = "";
        for f in &findings {
            if f.file != last {
                println!("\x1b[1m{}\x1b[0m", f.file);
                last = &f.file;
            }
            let tag = match (f.severity, f.blocked) {
                (Severity::Error, _) => "\x1b[31merror\x1b[0m",
                (Severity::Warn, true) => "\x1b[33mblocked\x1b[0m",
                (Severity::Warn, false) => "\x1b[33mwarn\x1b[0m",
            };
            println!(
                "  {:>4}:{:<4} {} {:<26} {} \x1b[90m({})\x1b[0m",
                f.line, f.col, tag, f.code, f.message, f.rule
            );
            if !f.hint.is_empty() {
                println!("        \x1b[90mhint: {}\x1b[0m", f.hint);
            }
        }
        println!(
            "\x1b[90m{} file(s) · {} error(s) · {} warning(s) · {} blocked{}{}\x1b[0m",
            files,
            errors,
            warnings,
            blocked,
            if strict { " · strict" } else { "" },
            if errors == 0 && warnings == 0 && blocked == 0 { " · clean" } else { "" },
        );
    }

    if strict && blocked > 0 {
        2
    } else if errors > 0 || (strict && (warnings > 0 || blocked > 0)) {
        1
    } else {
        0
    }
}

// ── Tests ───────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    fn swallows_of(src: &str) -> Vec<(usize, usize)> {
        swallows(src)
    }

    #[test]
    fn empty_catch_is_a_swallow() {
        let hits = swallows_of("try { f() } catch (e) {}");
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn commented_catch_is_intentional() {
        assert!(swallows_of("try { f() } catch (e) { /* probe: unknown */ }").is_empty());
    }

    #[test]
    fn handled_catch_is_not() {
        assert!(swallows_of("try { f() } catch (e) { log(e) }").is_empty());
    }

    #[test]
    fn catch_inside_a_string_or_comment_is_ignored() {
        assert!(swallows_of("const s = 'catch (e) {}'; // catch (e) {}").is_empty());
    }

    #[test]
    fn imports_use_the_bundler_extractor_and_resolve_relative_paths() {
        let dir = std::env::temp_dir().join(format!("sofuu-lint-graph-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("sub/dep.js"), "export const x = 1;\n").unwrap();
        let path = dir.join("main.js");
        let code = "import { x } from './sub/dep.js';\nimport y from './missing.js';\n";
        std::fs::write(&path, code).unwrap();
        let mut f = Vec::new();
        check_imports(&path.to_string_lossy(), code, &mut f);
        assert_eq!(f.len(), 1, "only the missing import is reported");
        assert!(f[0].message.contains("./missing.js"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn masks_strings_comments_and_regex() {
        let src = "const a = 1; // { }\nconst b = '{';\nconst re = /[{}]/;\nconst c = a / b;\n";
        let masked = mask_js(src);
        assert_eq!(masked.matches('{').count(), 0, "braces in comment/string/regex are masked");
        assert!(masked.contains("a / b"), "division is not treated as a regex");
        assert_eq!(masked.chars().count(), src.chars().count());
    }

    #[test]
    fn matching_is_string_aware_via_the_mask() {
        let masked: Vec<char> = mask_js("f({ a: '}' })").chars().collect();
        let open = masked.iter().position(|c| *c == '{').unwrap();
        let close = matching(&masked, open).unwrap();
        assert_eq!(masked[close], '}');
    }

    fn trap_codes(src: &str) -> Vec<&'static str> {
        let mut f = Vec::new();
        check_budget_traps("a.js", src, &mut f);
        f.iter().map(|x| x.code).collect()
    }

    #[test]
    fn agent_define_without_budget_is_flagged() {
        assert!(trap_codes("sofuu.agent.define({ name: 'x' });").contains(&"LINT_BUDGET"));
        assert!(!trap_codes(
            "sofuu.agent.define({ maxSteps: 5, maxWallMs: 1000, maxTokens: 100 });"
        )
        .contains(&"LINT_BUDGET"));
    }

    #[test]
    fn fetch_without_timeout_is_flagged_but_with_one_is_clean() {
        assert!(trap_codes("fetch('https://x/y');").contains(&"LINT_FETCH_TIMEOUT"));
        assert!(!trap_codes("fetch('https://x/y', { timeout: 500 });").contains(&"LINT_FETCH_TIMEOUT"));
        assert!(!trap_codes("fetch('https://x/y', { signal });").contains(&"LINT_FETCH_TIMEOUT"));
    }

    #[test]
    fn unbounded_loop_growth_is_flagged() {
        assert!(trap_codes("while (true) { rows.push(1); }").contains(&"LINT_UNBOUNDED_GROWTH"));
        assert!(!trap_codes("while (rows.length < 10) { rows.push(1); }").contains(&"LINT_UNBOUNDED_GROWTH"));
    }

    #[test]
    fn env_forwarding_is_flagged() {
        assert!(trap_codes("spawn(cmd, { env: process.env });").contains(&"LINT_ENV_FORWARD"));
    }

    #[test]
    fn comments_keep_urls_visible_but_urls_in_comments_do_not_count() {
        let visible = strip_comments_keep_strings("// https://no.example\nfetch('https://yes.example');");
        assert!(visible.contains("https://yes.example"));
        assert!(!visible.contains("no.example"));
    }

    #[test]
    fn relative_imports_resolve_against_the_file() {
        let dir = std::env::temp_dir().join(format!("sofuu-lint-imports-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("dep.js"), "export const x = 1;\n").unwrap();
        assert!(resolve_relative(&dir, "./dep.js"));
        assert!(resolve_relative(&dir, "./dep"));
        assert!(!resolve_relative(&dir, "./missing"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn capability_scan_names_hosts_and_fs() {
        let caps = scan_caps("fetch('https://api.example.com/x'); const s = readFileSync('a');");
        assert!(caps.iter().any(|c| c.op == "net.fetch" && c.target == "api.example.com"));
        assert!(caps.iter().any(|c| c.op == "fs.read"));
    }

    #[test]
    fn plugin_shape_is_checked() {
        let mut f = Vec::new();
        check_plugin_static("plugins/a.js", "export const x = 1;", &mut f);
        assert!(f.iter().any(|x| x.code == "LINT_PLUGIN_EXPORT"));
        assert!(f.iter().any(|x| x.code == "LINT_PLUGIN_SHAPE"));
    }

    #[test]
    fn json_secret_scan_ignores_indirection() {
        let mut f = Vec::new();
        scan_json_secrets(
            &serde_json::json!({"api_key": "sk-live", "other": {"token": "env:TOK"}}),
            "c.json",
            "",
            &mut f,
        );
        assert_eq!(f.len(), 1, "only the literal secret is reported");
    }

    #[test]
    fn kaze_check_reports_parse_errors() {
        let dir = std::env::temp_dir().join(format!("sofuu-lint-kaze-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.kaze");
        let src = "action main(:\n";
        std::fs::write(&path, src).unwrap();
        let mut f = Vec::new();
        check_kaze(&path.to_string_lossy(), src, &mut f);
        assert!(f.iter().any(|x| x.code == "LINT_KAZE_PARSE"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn policy_wildcards_and_unreachable_denies_are_reported() {
        let dir = std::env::temp_dir().join(format!("sofuu-lint-policy-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("policy.json");
        std::fs::write(
            &path,
            r#"{"tools":{"allow":[],"deny":["web"]},"net":{"allow":["bad*middle*"]}}"#,
        )
        .unwrap();
        let value: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let mut f = Vec::new();
        check_policy_doc(&path, "policy.json", &value, &mut f);
        let codes: Vec<&str> = f.iter().map(|x| x.code).collect();
        assert!(codes.contains(&"LINT_POLICY_WILDCARD"));
        assert!(codes.contains(&"LINT_POLICY_UNREACHABLE"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ── the compiler gate ────────────────────────────────────────

    fn fatal_codes(a: &crate::compiler_strict::Audit) -> Vec<&str> {
        a.fatal().map(|i| i.code.as_str()).collect()
    }

    #[test]
    fn a_plain_script_passes_the_strict_gate() {
        let a = audit_source("export const answer = 40 + 2;\n", "agent.js", None, true);
        assert!(a.blocking().is_none(), "{:?}", fatal_codes(&a));
        assert!(a.caps.is_empty());
    }

    #[test]
    fn sensitive_surfaces_need_a_policy() {
        let a = audit_source(
            "await fetch('https://api.example.com/v1/x', { timeout: 1000 });\n",
            "agent.js",
            None,
            true,
        );
        assert_eq!(fatal_codes(&a), vec!["E_STRICT_POLICY"]);
        assert_eq!(a.caps[0].op, "net.fetch");
        assert_eq!(a.caps[0].target, "api.example.com");

        /* --no-policy relaxes exactly this rule and nothing else. */
        let relaxed = audit_source(
            "await fetch('https://api.example.com/v1/x', { timeout: 1000 });\n",
            "agent.js",
            None,
            false,
        );
        assert!(relaxed.blocking().is_none(), "{:?}", fatal_codes(&relaxed));
    }

    #[test]
    fn the_policy_engine_decides_capabilities_not_the_compiler() {
        let deny: serde_json::Value = serde_json::json!({
            "net": {"allow": ["other.example.com"]}
        });
        let a = audit_source(
            "await fetch('https://api.example.com/v1/x', { timeout: 1000 });\n",
            "agent.js",
            Some(&deny),
            true,
        );
        assert!(fatal_codes(&a).contains(&"E_STRICT_CAPABILITY"), "{:?}", fatal_codes(&a));

        let allow: serde_json::Value = serde_json::json!({
            "net": {"allow": ["api.example.com"]}
        });
        let ok = audit_source(
            "await fetch('https://api.example.com/v1/x', { timeout: 1000 });\n",
            "agent.js",
            Some(&allow),
            true,
        );
        assert!(ok.blocking().is_none(), "{:?}", fatal_codes(&ok));
    }

    #[test]
    fn an_unbounded_loop_or_timeoutless_fetch_blocks_even_without_a_policy() {
        let a = audit_source("while (true) { tick(); }\n", "agent.js", None, false);
        assert!(fatal_codes(&a).contains(&"LINT_UNBOUNDED_LOOP"), "{:?}", fatal_codes(&a));

        let b = audit_source("await fetch('https://x.test/a');\n", "agent.js", None, false);
        assert!(fatal_codes(&b).contains(&"LINT_FETCH_TIMEOUT"), "{:?}", fatal_codes(&b));
    }

    #[test]
    fn a_declared_ceiling_and_timeout_pass() {
        let src = "const maxSteps = 10, maxWallMs = 5000;\n\
                   while (true) { if (steps++ > maxSteps) break; await fetch('https://x.test/a', { timeout: 900 }); }\n";
        let a = audit_source(src, "agent.js", None, false);
        assert!(a.blocking().is_none(), "{:?}", fatal_codes(&a));
    }

    #[test]
    fn a_hardcoded_credential_is_fatal() {
        let a = audit_source(
            "const k = 'sk-abcdefghijklmnopqrstuvwx';\n",
            "agent.js",
            None,
            false,
        );
        assert!(fatal_codes(&a).contains(&"E_STRICT_SECRET"), "{:?}", fatal_codes(&a));
    }

    #[test]
    fn ordinary_hyphenated_identifiers_are_not_credentials() {
        for src in [
            "const f = 'task-list';\n",
            "const f = 'disk-space';\n",
            "const f = 'risk-free';\n",
        ] {
            let a = audit_source(src, "agent.js", None, false);
            assert!(
                a.blocking().is_none(),
                "{src}: {:?}",
                fatal_codes(&a)
            );
        }
    }

    #[test]
    fn heuristic_hot_path_advice_does_not_block_a_build() {
        let src = "createServer(function () {\n  writeFileSync('x', 'y');\n});\n";
        let a = audit_source(src, "serve.js", None, false);
        assert!(
            a.issues.iter().any(|i| i.code == "LINT_SYNC_IO_HOT_PATH"),
            "{:?}",
            a.issues.iter().map(|i| i.code.as_str()).collect::<Vec<_>>()
        );
        assert!(a.blocking().is_none());
    }

    #[test]
    fn capability_scanner_matches_api_prefixes_on_identifier_boundaries() {
        let noise = "const note = 'my_wasm_note'; gui.open(); const m = wasm; ui.paint(); mcp.count;\n\
                     const q = 'mysofuu.wasmX'; const sofuu = { wasm_note: 1 };\n";
        let caps = scan_caps(noise);
        assert!(
            caps.is_empty(),
            "identifier-embedded substrings are not capabilities: {:?}",
            caps.iter().map(|c| (c.op, c.target.as_str())).collect::<Vec<_>>()
        );

        let caps = scan_caps(
            "sofuu.wasm.instantiate(); sofuu.ui.render(); sofuu.mcp.call('x'); \
             sofuu.spawn('ls'); sofuu.ai.prompt('q'); sofuu.memory.open(); sofuu.kaze.run();",
        );
        for op in [
            "wasm.invoke",
            "ui.render",
            "mcp.call",
            "shell.spawn",
            "ai.invoke",
            "memory.open",
            "kaze.run",
        ] {
            assert!(caps.iter().any(|c| c.op == op), "missing {op}");
        }
    }

    #[test]
    fn capability_scanner_reads_import_specifiers_inside_strings() {
        let caps = scan_caps("const cp = require('child_process'); cp.execSync('ls');\n");
        assert!(
            caps.iter().any(|c| c.op == "shell.spawn"),
            "{:?}",
            caps.iter().map(|c| c.op).collect::<Vec<_>>()
        );
    }

    #[test]
    fn capability_scanner_ignores_ordinary_calls_and_foreign_dotted_prefixes() {
        /* Fixed substrings: confirm()/transform()/inform() contain "rm(" and
         * my_stat() contains "stat(", but none is a filesystem call. */
        let caps = scan_caps(
            "confirm('ok'); transform(x); inform(x); my_stat(); \
             const other = { sofuu: { wasm: { invoke() {} }, ui: { render() {} } } }; \
             other.sofuu.wasm.invoke(); other.sofuu.ui.render();",
        );
        assert!(
            caps.is_empty(),
            "ordinary calls and foreign dotted prefixes are not capabilities: {:?}",
            caps.iter().map(|c| (c.op, c.target.as_str())).collect::<Vec<_>>()
        );

        /* The genuine calls are still detected. */
        let caps = scan_caps(
            "readFileSync('a'); writeFileSync('b', 'c'); stat('x'); \
             sofuu.wasm.instantiate(); sofuu.agent.run('a'); sofuu.rlm.query('c', 'q'); sofuu.drone.mission(d, m);",
        );
        for op in ["fs.read", "fs.write", "wasm.invoke", "agent.run", "rlm.query", "drone.run"] {
            assert!(caps.iter().any(|c| c.op == op), "missing {op}: {:?}", caps.iter().map(|c| c.op).collect::<Vec<_>>());
        }
        assert!(
            !scan_caps("globalThis.sofuu.wasm.invoke();").iter().any(|c| c.op == "wasm.invoke"),
            "a dotted property of another object is not the sofuu surface"
        );
    }

    #[test]
    fn audit_source_ignores_the_bundler_preamble() {
        let bundled = format!("{}{}", crate::bundler::PREAMBLE, "console.log('hi');\n");
        let a = audit_source(&bundled, "bundle.js", None, true);
        assert!(a.blocking().is_none(), "{:?}", fatal_codes(&a));
        assert!(a.caps.is_empty(), "the preamble is not user code");
    }

    fn kaze_audit(src: &str, policy: Option<&serde_json::Value>) -> crate::compiler_strict::Audit {
        audit_kaze_source(src, "agent.kaze", policy, true)
    }

    #[test]
    fn kaze_audit_turns_needs_into_policy_capabilities() {
        let src = "needs: log, lidar, ai\n\naction main():\n    return 1\n";
        let a = kaze_audit(src, None);
        assert!(a.blocking().is_none(), "{:?}", fatal_codes(&a));
        let targets: Vec<&str> = a.caps.iter().map(|c| c.target.as_str()).collect();
        let lidar = if cfg!(feature = "robotics") { "kaze.sensor.*" } else { "kaze.device.*" };
        assert_eq!(targets, vec!["kaze.log.*", lidar, "kaze.ai.*"]);
        assert!(a.caps.iter().all(|c| c.op == "tool.run"));
    }

    #[test]
    fn kaze_audit_requires_the_attached_policy_to_cover_needs() {
        let src = "needs: log\n\naction main():\n    return 1\n";
        let allow: serde_json::Value = serde_json::json!({"tools":{"allow":["kaze.*"]}});
        let ok = kaze_audit(src, Some(&allow));
        assert!(ok.blocking().is_none(), "{:?}", fatal_codes(&ok));

        let wrong: serde_json::Value = serde_json::json!({"tools":{"allow":["kaze.drone.*"]}});
        let denied = kaze_audit(src, Some(&wrong));
        assert!(fatal_codes(&denied).contains(&"E_STRICT_CAPABILITY"), "{:?}", fatal_codes(&denied));

        let no_rules: serde_json::Value = serde_json::json!({"net":{"allow":["example.com"]}});
        let missing = kaze_audit(src, Some(&no_rules));
        assert!(fatal_codes(&missing).contains(&"E_STRICT_CAPABILITY"), "{:?}", fatal_codes(&missing));

        let empty: serde_json::Value = serde_json::json!({"tools":{"allow":[]}});
        let empty = kaze_audit(src, Some(&empty));
        assert!(fatal_codes(&empty).contains(&"E_STRICT_CAPABILITY"), "{:?}", fatal_codes(&empty));
    }

    #[test]
    fn kaze_audit_refuses_a_policy_that_would_ask_at_runtime() {
        let src = "needs: log\n\naction main():\n    return 1\n";
        let ask: serde_json::Value =
            serde_json::json!({"tools":{"allow":["kaze.*"]},"approval":{"mode":"always"}});
        let a = kaze_audit(src, Some(&ask));
        assert!(fatal_codes(&a).contains(&"E_STRICT_APPROVAL"), "{:?}", fatal_codes(&a));
    }

    #[test]
    fn kaze_audit_maps_parse_secret_and_param_findings() {
        let parse = audit_kaze_source("action main(:\n", "bad.kaze", None, true);
        assert!(fatal_codes(&parse).contains(&"E_STRICT_KAZE_PARSE"), "{:?}", fatal_codes(&parse));

        let secret_src = "needs: log\n\naction main():\n    let k = \"sk-abcdefghijklmnopqrstuvwx\"\n    return 1\n";
        let secret = audit_kaze_source(secret_src, "s.kaze", None, true);
        assert!(fatal_codes(&secret).contains(&"E_STRICT_KAZE_SECRET"), "{:?}", fatal_codes(&secret));

        let literal = "needs: log\n\naction main(token=\"abc\"):\n    return 1\n";
        let schema = audit_kaze_source(literal, "d.kaze", None, true);
        assert!(
            fatal_codes(&schema).contains(&"E_STRICT_KAZE_PARAM_SCHEMA"),
            "{:?}",
            fatal_codes(&schema)
        );
    }

    #[test]
    fn kaze_audit_requires_lowercase_parameter_names() {
        /* The Kaze lexer splits `my-param` into two IDENT params, so the
         * schema check sees names that are identifiers by construction. */
        let hyphen = audit_kaze_source(
            "needs: log\n\naction main(my-param):\n    return 1\n",
            "agent.kaze",
            None,
            true,
        );
        assert!(hyphen.blocking().is_none(), "{:?}", fatal_codes(&hyphen));
        let upper = audit_kaze_source(
            "needs: log\n\naction main(userId):\n    return 1\n",
            "agent.kaze",
            None,
            true,
        );
        assert!(
            fatal_codes(&upper).contains(&"E_STRICT_KAZE_PARAM_SCHEMA"),
            "{:?}",
            upper.issues
        );
        let ok = audit_kaze_source(
            "needs: log\n\naction main(user_id):\n    return 1\n",
            "agent.kaze",
            None,
            true,
        );
        assert!(ok.blocking().is_none(), "{:?}", fatal_codes(&ok));
    }
}
