// test_cmd.rs - `sofuu test`: the isolated, Sofuu-native test runner.
//
// PLAN-SOFUU-LINT-AND-TEST-CLI Part II.
//
// Isolation model: every discovered test file runs in a FRESH worker
// process (`sofuu __test-worker <file>`), never on a shared heap. A timer,
// a mutated global, an open brain handle or a native fault in file A can
// therefore neither corrupt nor leak into file B. The parent keeps only
// files and marker lines; the worker owns the QuickJS heap.
//
//   parent  discover *.test.* / *.spec.* → bounded pool (--jobs) → parse
//           `__SOFUU_TEST__ {json}` lines → reporters → deterministic exit
//   worker  boot the runtime, inflate+eval the harness (test_runner.bc.gz,
//           only in this process), eval the file, pump the job queue
//
// Reaping: each worker is its own process GROUP (setpgid), so a timeout or
// a crash kills the worker and every descendant with one kill(-pgid). The
// parent can never wedge CI on a zombie.
//
// Truthful accounting (RULES.md 1.9): SKIP and BLOCKED are their own
// statuses and are never counted as PASS. `--strict` refuses test.only and
// treats BLOCKED as a failure (exit 2).
//
// Exit codes: 0 all passed · 1 a test failed · 2 usage, or BLOCKED under
// --strict.

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

use sofuu_ffi::SofuuRuntime;

pub const USAGE: &str = "\
Usage: sofuu test [paths...] [--filter <text>] [--jobs <N>] [--bail]
                  [--timeout <ms>] [--strict] [--repeat <N>] [--shuffle]
                  [--seed <u64>] [--reporter pretty|json|tap|junit] [--json]

Runs every *.test.{js,ts,kaze} and *.spec.{js,ts,kaze} file under the given
paths (default: .) in its own isolated worker process.

Flags:
  --filter <text>   only run files whose path contains <text>
                    (a file may set its own worker env with a header line
                     `// sofuu-test-env: KEY=VALUE`)
  --jobs <N>        parallel worker processes (default: CPU count, max 8)
  --bail            stop scheduling after the first failing file
  --timeout <ms>    per-test and per-file wall deadline (default: 10000)
  --strict          refuse test.only; BLOCKED counts as failure (exit 2)
  --repeat <N>      run the whole selection N times
  --shuffle         randomize file order (with --seed for reproducibility)
  --seed <u64>      shuffle seed (default: 1)
  --reporter <r>    pretty | json | tap | junit (default: pretty)
  --json            alias for --reporter json
  -h, --help        this help

Test files import the standard surface from `sofuu:test`:
  describe, test/it, test.skip, test.only, test.each,
  beforeAll, afterAll, beforeEach, afterEach,
  expect(x).{toBe,toEqual,toMatchObject,toThrow,rejects.toThrow,...}

Test options:
  test(\"name\", { budget: { maxFootprintMb, maxWallMs, zeroLeakedFds,
                         zeroChildPids } }, async (ctx) => ...)
  ctx.tempBrain({ dim })  isolated .qtsq store, flushed and round-tripped
  ctx.renderUi(app, o)   render a v2 UI app twice in a child process; asserts a
                         clean audit, byte-identical PNGs and a reaped child
                         (residual Metal/font mmap accounting is NOT asserted:
                          that needs the W_UI lifecycle worker)
  ctx.withChaos(k, fn)   scoped fault injection (fetch/fs); uninjectable kinds
                         are refused as BLOCKED

Exit codes: 0 passed · 1 failed · 2 usage / BLOCKED under --strict";

pub const WORKER_CMD: &str = "__test-worker";
const MARKER: &str = "__SOFUU_TEST__ ";

/// The harness, carried gzipped so a normal boot never pays for it. It is
/// inflated only inside a test worker (PLAN-SOFUU-LINT-AND-TEST-CLI LT2).
const TEST_RUNNER_BC_GZ: &[u8] = include_bytes!("../../../src/js/test_runner.bc.gz");
#[cfg(debug_assertions)]
const TEST_RUNNER_JS: &str = include_str!("../../../src/js/test_runner.js");
#[cfg(not(debug_assertions))]
const TEST_RUNNER_JS: &str = "";

// ── CLI ──────────────────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum Reporter {
    Pretty,
    Json,
    Tap,
    Junit,
}

struct Options {
    paths: Vec<String>,
    filter: Option<String>,
    jobs: usize,
    /// --jobs was given: never override an operator's explicit choice.
    jobs_explicit: bool,
    bail: bool,
    timeout_ms: u64,
    strict: bool,
    repeat: usize,
    shuffle: bool,
    seed: u64,
    reporter: Reporter,
}

impl Default for Options {
    fn default() -> Self {
        let cpus = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        Options {
            paths: Vec::new(),
            filter: None,
            jobs: cpus.min(8),
            jobs_explicit: false,
            bail: false,
            timeout_ms: 10_000,
            strict: false,
            repeat: 1,
            shuffle: false,
            seed: 1,
            reporter: Reporter::Pretty,
        }
    }
}

fn parse_args(args: &[String]) -> Result<Options, String> {
    let mut o = Options::default();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--filter" => {
                i += 1;
                o.filter = Some(args.get(i).ok_or("--filter needs a value")?.clone());
            }
            "--jobs" | "-j" => {
                i += 1;
                o.jobs = args.get(i).ok_or("--jobs needs a number")?.parse().map_err(|_| "--jobs needs a number")?;
                o.jobs_explicit = true;
            }
            "--bail" => o.bail = true,
            "--timeout" => {
                i += 1;
                o.timeout_ms = args.get(i).ok_or("--timeout needs milliseconds")?.parse().map_err(|_| "--timeout needs milliseconds")?;
            }
            "--strict" => o.strict = true,
            "--repeat" => {
                i += 1;
                o.repeat = args.get(i).ok_or("--repeat needs a count")?.parse().map_err(|_| "--repeat needs a count")?;
            }
            "--shuffle" => o.shuffle = true,
            "--seed" => {
                i += 1;
                o.seed = args.get(i).ok_or("--seed needs a number")?.parse().map_err(|_| "--seed needs a number")?;
            }
            "--reporter" => {
                i += 1;
                o.reporter = match args.get(i).map(String::as_str) {
                    Some("pretty") => Reporter::Pretty,
                    Some("json") => Reporter::Json,
                    Some("tap") => Reporter::Tap,
                    Some("junit") => Reporter::Junit,
                    Some(other) => return Err(format!("unknown reporter '{other}' (pretty|json|tap|junit)")),
                    None => return Err("--reporter needs a value".into()),
                };
            }
            "--json" => o.reporter = Reporter::Json,
            a if a.starts_with('-') && a != "-" => return Err(format!("unknown flag '{a}'")),
            a => o.paths.push(a.to_string()),
        }
        i += 1;
    }
    if o.jobs == 0 {
        o.jobs = 1;
    }
    if o.repeat == 0 {
        o.repeat = 1;
    }
    Ok(o)
}

pub fn print_help() {
    println!("{USAGE}");
}

// ── Discovery ──────────────────────────────────────────────────

fn is_test_file(path: &Path) -> bool {
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
    [".test.js", ".test.ts", ".test.kaze", ".spec.js", ".spec.ts", ".spec.kaze"]
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

fn discover(opts: &Options) -> Vec<PathBuf> {
    let roots: Vec<String> = if opts.paths.is_empty() {
        vec![".".to_string()]
    } else {
        opts.paths.clone()
    };
    let mut files = Vec::new();
    for root in roots {
        // One traversal rule for the whole developer CLI (lint owns it):
        // skip VCS/dependency/build/state dirs and never follow symlinks.
        crate::lint_cmd::walk(Path::new(&root), &mut files);
    }
    files.retain(|p| is_test_file(p));
    files.sort();
    files.dedup();
    if let Some(f) = &opts.filter {
        files.retain(|p| p.to_string_lossy().contains(f.as_str()));
    }
    files
}

fn shuffle<T>(v: &mut [T], seed: u64) {
    let mut s = seed;
    for i in (1..v.len()).rev() {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let j = (s >> 33) as usize % (i + 1);
        v.swap(i, j);
    }
}

// ── Result model ───────────────────────────────────────────────

#[derive(Clone, Copy, PartialEq, Eq)]
enum CaseStatus {
    Pass,
    Fail,
    Skip,
    Blocked,
}

impl CaseStatus {
    fn as_str(self) -> &'static str {
        match self {
            CaseStatus::Pass => "pass",
            CaseStatus::Fail => "fail",
            CaseStatus::Skip => "skip",
            CaseStatus::Blocked => "blocked",
        }
    }
    fn of(s: &str) -> CaseStatus {
        match s {
            "pass" => CaseStatus::Pass,
            "fail" => CaseStatus::Fail,
            "skip" => CaseStatus::Skip,
            _ => CaseStatus::Blocked,
        }
    }
}

struct CaseResult {
    name: String,
    status: CaseStatus,
    duration_ms: u64,
    error: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FileStatus {
    Pass,
    Fail,
    Blocked,
}

impl FileStatus {
    fn as_str(self) -> &'static str {
        match self {
            FileStatus::Pass => "pass",
            FileStatus::Fail => "fail",
            FileStatus::Blocked => "blocked",
        }
    }
}

struct FileResult {
    file: String,
    status: FileStatus,
    reason: Option<String>,
    duration_ms: u64,
    cases: Vec<CaseResult>,
}

impl FileResult {
    fn failed(file: String, reason: String) -> Self {
        FileResult { file, status: FileStatus::Fail, reason: Some(reason), duration_ms: 0, cases: Vec::new() }
    }
}

// ── Entry point ────────────────────────────────────────────────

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
    let mut opts = opts;
    if !opts.jobs_explicit {
        opts.jobs = adaptive_jobs();
    }
    let files = discover(&opts);
    if files.is_empty() {
        eprintln!(
            "\x1b[31mError:\x1b[0m no test files found (expected *.test.{{js,ts,kaze}} or *.spec.{{js,ts,kaze}})"
        );
        return 1;
    }

    let tmp_root = std::env::temp_dir().join(format!(
        "sofuu-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    if let Err(e) = std::fs::create_dir_all(&tmp_root) {
        eprintln!("\x1b[31mError:\x1b[0m cannot create worker temp dir: {e}");
        return 2;
    }

    let started = Instant::now();
    let mut all: Vec<FileResult> = Vec::new();
    for round in 0..opts.repeat {
        let mut round_files = files.clone();
        if opts.shuffle {
            shuffle(&mut round_files, opts.seed.wrapping_add(round as u64));
        }
        let results = run_pool(&round_files, &opts, &tmp_root);
        let stop = opts.bail && results.iter().any(|r| r.status == FileStatus::Fail);
        for mut r in results {
            if opts.repeat > 1 {
                r.file = format!("{} (repeat {})", r.file, round + 1);
            }
            all.push(r);
        }
        if stop {
            break;
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_root);

    report(&all, &opts, started.elapsed());
    exit_code(&all, &opts)
}

fn exit_code(results: &[FileResult], opts: &Options) -> i32 {
    let failed = results.iter().any(|r| r.status == FileStatus::Fail);
    // --strict refuses ANY blocked test, including one in a file that also
    // had passing tests (the file verdict is Pass, the prerequisite is not).
    let blocked = results.iter().any(|r| {
        r.status == FileStatus::Blocked
            || r.cases.iter().any(|c| c.status == CaseStatus::Blocked)
    });
    if failed {
        1
    } else if blocked && opts.strict {
        2
    } else {
        0
    }
}

// ── Parallel pool ─────────────────────────────────────────────

/// Default worker count: CPU cores bounded by the governor's spendable RAM
/// (~96 MiB per worker for a QuickJS heap plus a brain), capped at 8.
fn adaptive_jobs() -> usize {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let ram_jobs = crate::rt::budget_governor::BudgetGovernor::global()
        .sample()
        .spendable_bytes
        .map(|b| (b / (96 * 1024 * 1024)).max(1) as usize)
        .unwrap_or(cpus);
    cpus.min(ram_jobs).clamp(1, 8)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

fn run_pool(files: &[PathBuf], opts: &Options, tmp_root: &Path) -> Vec<FileResult> {
    let queue: Mutex<VecDeque<(usize, PathBuf)>> =
        Mutex::new(files.iter().cloned().enumerate().collect());
    let results: Mutex<Vec<(usize, FileResult)>> = Mutex::new(Vec::new());
    let bail = AtomicBool::new(false);
    let jobs = opts.jobs.max(1).min(files.len());

    std::thread::scope(|scope| {
        for _ in 0..jobs {
            scope.spawn(|| loop {
                if opts.bail && bail.load(Ordering::SeqCst) {
                    break;
                }
                let next = lock(&queue).pop_front();
                let Some((idx, path)) = next else { break };
                let res = run_file(idx, &path, opts, tmp_root);
                let failed = res.status == FileStatus::Fail;
                lock(&results).push((idx, res));
                if failed && opts.bail {
                    bail.store(true, Ordering::SeqCst);
                }
            });
        }
    });

    let mut v = results.into_inner().unwrap_or_else(|p| p.into_inner());
    // Indices are unique; an unstable sort is the same order for less code.
    v.sort_unstable_by_key(|(i, _)| *i);
    v.into_iter().map(|(_, r)| r).collect()
}

fn run_file(idx: usize, path: &Path, opts: &Options, tmp_root: &Path) -> FileResult {
    let started = Instant::now();
    let display = path.to_string_lossy().to_string();
    let dir = tmp_root.join(format!("w{idx}"));
    if let Err(e) = std::fs::create_dir_all(&dir) {
        return FileResult::failed(display, format!("cannot create worker dir: {e}"));
    }
    let out_path = dir.join("stdout");
    let err_path = dir.join("stderr");
    let (out_file, err_file) = match (std::fs::File::create(&out_path), std::fs::File::create(&err_path)) {
        (Ok(a), Ok(b)) => (a, b),
        _ => return FileResult::failed(display, "cannot create worker output files".into()),
    };

    let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("sofuu"));
    let mut cmd = Command::new(exe);
    // Per-file environment directives (e.g. SOFUU_NO_SHELL=1 for the shell
    // inventory spec) apply to this worker only. Isolation is what makes
    // that safe: no other test file shares the process.
    for (k, v) in file_env_directives(path) {
        cmd.env(k, v);
    }
    cmd.arg(WORKER_CMD)
        .arg(path)
        .arg("--timeout")
        .arg(opts.timeout_ms.to_string())
        .arg("--tmp")
        .arg(&dir)
        .stdin(Stdio::null())
        .stdout(Stdio::from(out_file))
        .stderr(Stdio::from(err_file));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => return FileResult::failed(display, format!("cannot spawn worker: {e}")),
    };
    let pid = child.id();

    // The worker enforces the per-test deadline itself; this is the hard
    // backstop for a synchronous hang the harness cannot interrupt.
    let hard = Duration::from_millis(opts.timeout_ms.saturating_add(3_000));
    let deadline = Instant::now() + hard;
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => {
                if Instant::now() >= deadline {
                    timed_out = true;
                    kill_group(pid);
                    let _ = child.kill();
                    break;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                kill_group(pid);
                let _ = child.kill();
                break;
            }
        }
    }
    let status = child.wait().ok();

    let stdout = std::fs::read_to_string(&out_path).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err_path).unwrap_or_default();
    let mut res = parse_worker(&display, &stdout, &stderr, timed_out, status, opts);
    res.duration_ms = started.elapsed().as_millis() as u64;
    let _ = std::fs::remove_dir_all(&dir);
    res
}

/// Header directives of the form `// sofuu-test-env: KEY=VALUE[, KEY=VALUE]`
/// (first 80 lines). They configure the file's own worker process; a file
/// that needs the operator's kill switch (SOFUU_NO_SHELL) or a daemon cadence
/// (SOFUU_DAEMON_INTERVAL_MS) can therefore stay a faithful test instead of a
/// weakened one.
fn file_env_directives(path: &Path) -> Vec<(String, String)> {
    let Ok(text) = std::fs::read_to_string(path) else { return Vec::new() };
    let mut out = Vec::new();
    for line in text.lines().take(80) {
        let Some(rest) = line.trim().strip_prefix("//") else { continue };
        let Some(spec) = rest.trim().strip_prefix("sofuu-test-env:") else { continue };
        for kv in spec.split(',') {
            if let Some((k, v)) = kv.trim().split_once('=') {
                let (k, v) = (k.trim(), v.trim());
                if !k.is_empty() {
                    out.push((k.to_string(), v.to_string()));
                }
            }
        }
    }
    out
}

#[cfg(unix)]
fn kill_group(pid: u32) {
    // The worker is the leader of its own group (process_group(0)), so a
    // negative pid addresses it and every descendant at once.
    unsafe {
        libc::kill(-(pid as i32), libc::SIGKILL);
    }
}

#[cfg(not(unix))]
fn kill_group(_pid: u32) {}

// ── Worker output parsing ────────────────────────────────────

struct DoneSummary {
    passed: usize,
    failed: usize,
    skipped: usize,
    blocked: usize,
    only: bool,
}

fn parse_worker(
    file: &str,
    stdout: &str,
    stderr: &str,
    timed_out: bool,
    status: Option<std::process::ExitStatus>,
    opts: &Options,
) -> FileResult {
    let mut cases = Vec::new();
    let mut done: Option<DoneSummary> = None;
    let mut marker_status: Option<String> = None;
    let mut marker_reason: Option<String> = None;

    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix(MARKER) else { continue };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(rest) else { continue };
        match v.get("event").and_then(|e| e.as_str()) {
            Some("result") => cases.push(CaseResult {
                name: v.get("name").and_then(|n| n.as_str()).unwrap_or("<unnamed>").to_string(),
                status: CaseStatus::of(v.get("status").and_then(|s| s.as_str()).unwrap_or("fail")),
                duration_ms: v.get("durationMs").and_then(|d| d.as_u64()).unwrap_or(0),
                error: v.get("error").and_then(|e| e.as_str()).map(String::from),
            }),
            Some("done") => {
                done = Some(DoneSummary {
                    passed: v.get("passed").and_then(|n| n.as_u64()).unwrap_or(0) as usize,
                    failed: v.get("failed").and_then(|n| n.as_u64()).unwrap_or(0) as usize,
                    skipped: v.get("skipped").and_then(|n| n.as_u64()).unwrap_or(0) as usize,
                    blocked: v.get("blocked").and_then(|n| n.as_u64()).unwrap_or(0) as usize,
                    only: v.get("only").and_then(|b| b.as_bool()).unwrap_or(false),
                });
            }
            Some("file") => {
                marker_status = v.get("status").and_then(|s| s.as_str()).map(String::from);
                marker_reason = v.get("reason").and_then(|s| s.as_str()).map(String::from);
            }
            _ => {}
        }
    }

    let tail = || {
        let t = stderr.trim();
        if t.is_empty() {
            String::new()
        } else {
            let mut s: String = t.lines().rev().take(6).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n");
            s.insert(0, '\n');
            s
        }
    };

    let any_fail = cases.iter().any(|c| c.status == CaseStatus::Fail);
    let any_pass = cases.iter().any(|c| c.status == CaseStatus::Pass);
    let any_blocked = cases.iter().any(|c| c.status == CaseStatus::Blocked);
    // The harness counts what it emitted; a mismatch means a result line was
    // lost between the worker and this parser, and a lost failure must never
    // read as a pass.
    let lost_results: Option<usize> = done.as_ref().and_then(|d| {
        let reported = d.passed + d.failed + d.skipped + d.blocked;
        (reported != cases.len()).then_some(reported)
    });

    let (status, reason) = if timed_out {
        (FileStatus::Fail, Some(format!("timed out after {} ms; the worker and its descendants were killed", opts.timeout_ms)))
    } else if any_fail || matches!(marker_status.as_deref(), Some("fail")) {
        (FileStatus::Fail, marker_reason.clone().or_else(|| Some(format!("one or more tests failed{}", tail()))))
    } else if matches!(marker_status.as_deref(), Some("blocked")) {
        (FileStatus::Blocked, marker_reason.clone().or_else(|| Some("a prerequisite is unavailable".into())))
    } else if let Some(reported) = lost_results {
        (FileStatus::Fail, Some(format!(
            "the harness reported {reported} result(s) but only {} marker line(s) were received",
            cases.len()
        )))
    } else if done.is_none() {
        let how = match status {
            Some(s) if !s.success() => format!("the worker exited with {s}"),
            _ => "the worker exited before the suite completed".to_string(),
        };
        (FileStatus::Fail, Some(format!("{how}{}", tail())))
    } else if opts.strict && done.as_ref().map(|d| d.only).unwrap_or(false) {
        (FileStatus::Fail, Some("test.only was left behind (refused under --strict)".into()))
    } else if any_blocked && !any_pass {
        (FileStatus::Blocked, Some("every test was blocked on an unavailable prerequisite".into()))
    } else {
        (FileStatus::Pass, None)
    };

    FileResult { file: file.to_string(), status, reason, duration_ms: 0, cases }
}

// ── Worker ────────────────────────────────────────────────────

fn emit_result(name: &str, status: &str, duration_ms: u64, error: Option<&str>) {
    let err = error
        .map(crate::lint_cmd::json_str)
        .unwrap_or_else(|| "null".to_string());
    println!(
        "{MARKER}{{\"event\":\"result\",\"name\":{},\"status\":\"{status}\",\"durationMs\":{duration_ms},\"error\":{err}}}",
        crate::lint_cmd::json_str(name)
    );
    let _ = std::io::stdout().flush();
}

fn emit_done(passed: usize, failed: usize, skipped: usize, blocked: usize, only: bool) {
    println!(
        "{MARKER}{{\"event\":\"done\",\"passed\":{passed},\"failed\":{failed},\"skipped\":{skipped},\"blocked\":{blocked},\"only\":{only}}}"
    );
    let _ = std::io::stdout().flush();
}

fn emit_file(status: &str, reason: &str) {
    println!(
        "{MARKER}{{\"event\":\"file\",\"status\":\"{status}\",\"reason\":{}}}",
        crate::lint_cmd::json_str(reason)
    );
    let _ = std::io::stdout().flush();
}

pub fn worker_main(args: &[String]) -> i32 {
    let Some(file) = args.first().cloned() else {
        eprintln!("{WORKER_CMD}: missing test file");
        return 2;
    };
    let mut timeout_ms = 10_000u64;
    let mut tmp = String::from(".");
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--timeout" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    timeout_ms = v.parse().unwrap_or(10_000);
                }
            }
            "--tmp" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    tmp = v.clone();
                }
            }
            _ => {}
        }
        i += 1;
    }

    let rt = match SofuuRuntime::init() {
        Some(rt) => rt,
        None => {
            emit_file("blocked", "the runtime failed to initialize");
            return 0;
        }
    };

    if file.ends_with(".kaze") {
        return worker_kaze(&file, timeout_ms);
    }

    let ctx = rt.engine_ctx() as *mut sofuu_ffi::qjs::JSContext;
    if ctx.is_null() {
        emit_file("blocked", "the runtime has no engine context");
        return 0;
    }
    let tmp_json = serde_json::to_string(&tmp).unwrap_or_else(|_| "\".\"".into());
    let file_json = serde_json::to_string(&file).unwrap_or_else(|_| "\"\"".into());
    // The harness resolves relative helper paths (ctx.renderUi's app) against
    // the test file, not the runner's cwd.
    let _ = rt.eval_string(
        &format!("globalThis.__sofuuTestTmpDir = {tmp_json}; globalThis.__sofuuTestFile = {file_json};"),
        "<test-worker>",
    );
    unsafe {
        sofuu_ffi::bridge::register_global_fn(
            ctx,
            "__sofuuTestStats",
            js_test_stats as sofuu_ffi::qjs::JSCFunction,
        );
    }

    let bc = crate::shipped::inflate_static(TEST_RUNNER_BC_GZ, "src/js/test_runner.bc.gz");
    let loaded = unsafe {
        crate::shipped::eval_shipped_with_bytecode(
            ctx,
            TEST_RUNNER_JS,
            Some(bc),
            "<test-runner>",
        )
    };
    if !loaded {
        emit_file("blocked", "the test harness failed to load");
        return 0;
    }

    let src = match std::fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            emit_file("fail", &format!("cannot read '{file}': {e}"));
            return 0;
        }
    };
    let src = if file.ends_with(".ts") { crate::ts::strip(&src) } else { src };

    // eval_string auto-detects module source (see rt/engine.rs / the
    // eval_string_accepts_module_source test), which is what lets the file
    // import `sofuu:test`.
    if rt.eval_string(&src, &file) != 0 {
        emit_file("fail", "the test module failed to load (see stderr)");
        return 0;
    }

    // Registration is done; start execution. The returned promise is driven
    // by the job queue below, and every result is emitted by the harness as
    // it settles.
    let _ = rt.eval_string(&format!("__sofuuTest.run({timeout_ms});"), "<test-run>");

    // Pump the job queue: the harness's async run chain finishes here. A test
    // that never settles keeps the queue non-empty and the parent's hard
    // deadline kills this process group.
    rt.run_jobs();

    // LT3 teardown: the harness already round-tripped each temp brain through
    // a close/reopen; the worker additionally runs the real `brain verify`
    // integrity scrub and refuses a brain whose WAL journal was never
    // committed. A failure is a file-level verdict, not a silent pass.
    if let Some(problem) = verify_temp_brains(&tmp) {
        emit_file("fail", &problem);
    }
    0
}

/// Verify every `.qtsq` store left in the worker's temp dir and report any
/// uncommitted WAL journal. Returns one aggregated reason on failure.
fn verify_temp_brains(tmp: &str) -> Option<String> {
    let mut problems = Vec::new();
    let Ok(rd) = std::fs::read_dir(tmp) else { return None };
    // Only the top-level stores are brains; the `*.qtsq.d/` directories hold
    // segments, which are not standalone stores and would fail verification
    // by construction.
    for entry in rd.flatten() {
        let p = entry.path();
        let s = p.to_string_lossy().to_string();
        if p.is_file() && s.ends_with(".qtsq") {
            // `brain verify` is pure storage tooling; the eval closure is only
            // reachable from `brain migrate`, which is not used here.
            let mut no_engine = |_src: &str| -> Result<String, String> {
                Err("brain verify needs no JS engine".into())
            };
            // brain_cmd::run takes the full argv: args[2] is the subcommand.
            let argv = [
                "sofuu".to_string(),
                "brain".to_string(),
                "verify".to_string(),
                s.clone(),
                "--json".to_string(),
            ];
            let rc = crate::brain_cmd::run(&argv, &mut no_engine);
            if rc != 0 {
                problems.push(format!("brain verify failed for {s}"));
            }
        }
    }
    let mut files = Vec::new();
    collect_files(Path::new(tmp), &mut files);
    for f in files {
        let s = f.to_string_lossy().to_string();
        if s.ends_with(".wal") {
            problems.push(format!("uncommitted WAL journal left behind: {s}"));
        }
    }
    if problems.is_empty() {
        None
    } else {
        Some(problems.join("; "))
    }
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let p = entry.path();
        match std::fs::symlink_metadata(&p) {
            Ok(m) if m.is_dir() => collect_files(&p, out),
            Ok(m) if m.is_file() => out.push(p),
            _ => {}
        }
    }
}

// ── Native resource probe (budget assertions) ───────────────

unsafe extern "C" fn js_test_stats(
    ctx: *mut sofuu_ffi::qjs::JSContext,
    _this: sofuu_ffi::qjs::JSValueConst,
    _argc: std::os::raw::c_int,
    _argv: *const sofuu_ffi::qjs::JSValueConst,
) -> sofuu_ffi::qjs::JSValue {
    let json = test_stats_json();
    unsafe { sofuu_ffi::bridge::js_new_string(ctx, &json) }
}

fn test_stats_json() -> String {
    let footprint = process_footprint_bytes();
    format!(
        "{{\"footprintMb\":{:.3},\"footprintBytes\":{},\"fds\":{},\"children\":{}}}",
        footprint as f64 / (1024.0 * 1024.0),
        footprint,
        fd_count(),
        child_count(std::process::id())
    )
}

#[cfg(target_os = "macos")]
fn process_footprint_bytes() -> u64 {
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            std::process::id() as i32,
            libc::RUSAGE_INFO_V4,
            &mut info as *mut libc::rusage_info_v4 as *mut libc::rusage_info_t,
        );
        if rc == 0 {
            info.ri_phys_footprint
        } else {
            peak_rss_bytes()
        }
    }
}

#[cfg(target_os = "linux")]
fn process_footprint_bytes() -> u64 {
    // VmHWM = peak resident set, in kB.
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
        })
        .map(|kb| kb * 1024)
        .unwrap_or_else(peak_rss_bytes)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn process_footprint_bytes() -> u64 {
    peak_rss_bytes()
}

#[cfg(unix)]
fn peak_rss_bytes() -> u64 {
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        if libc::getrusage(libc::RUSAGE_SELF, &mut usage) != 0 {
            return 0;
        }
        let raw = usage.ru_maxrss.max(0) as u64;
        // macOS reports bytes; Linux and the BSDs report kilobytes.
        if cfg!(target_os = "macos") {
            raw
        } else {
            raw * 1024
        }
    }
}

#[cfg(not(unix))]
fn peak_rss_bytes() -> u64 {
    0
}

fn fd_count() -> usize {
    let dir = if cfg!(target_os = "linux") { "/proc/self/fd" } else { "/dev/fd" };
    std::fs::read_dir(dir).map(|rd| rd.count()).unwrap_or(0)
}

#[cfg(target_os = "macos")]
fn child_count(pid: u32) -> usize {
    extern "C" {
        fn proc_listchildpids(ppid: libc::c_int, buffer: *mut libc::c_void, buffersize: libc::c_int) -> libc::c_int;
    }
    let mut buf = [0i32; 64];
    let n = unsafe {
        proc_listchildpids(
            pid as libc::c_int,
            buf.as_mut_ptr() as *mut libc::c_void,
            (buf.len() * std::mem::size_of::<i32>()) as libc::c_int,
        )
    };
    if n <= 0 {
        0
    } else {
        n as usize / std::mem::size_of::<i32>()
    }
}

#[cfg(target_os = "linux")]
fn child_count(pid: u32) -> usize {
    std::fs::read_to_string(format!("/proc/{pid}/task/{pid}/children"))
        .map(|s| s.split_whitespace().count())
        .unwrap_or(0)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn child_count(_pid: u32) -> usize {
    0
}

// ── Kaze tests ───────────────────────────────────────────────

fn worker_kaze(file: &str, timeout_ms: u64) -> i32 {
    use crate::domains::kaze as sfs;

    let opts = sfs::RunOptions { timeout_ms, ..Default::default() };
    let mut outputs: Vec<String> = Vec::new();
    for _ in 0..2 {
        let prepared = match sfs::prepare_file(file) {
            Ok(p) => p,
            Err(e) => {
                emit_result("<kaze>", "fail", 0, Some(&format!("{}: {}", e.code, e.message)));
                emit_done(0, 1, 0, 0, false);
                return 0;
            }
        };
        match sfs::run_prepared_source(prepared, &opts) {
            Ok(report) => outputs.push(report.render_plain()),
            Err(e) => {
                // A missing capability is a BLOCKED prerequisite, not a test
                // failure: the file asks the host for something it does not have.
                let status = if e.code == "E_CAP_MISSING" { "blocked" } else { "fail" };
                emit_result("<kaze>", status, 0, Some(&format!("{}: {}", e.code, e.message)));
                emit_done(0, if status == "fail" { 1 } else { 0 }, 0, if status == "blocked" { 1 } else { 0 }, false);
                return 0;
            }
        }
    }
    // Two runs must agree: a Kaze test that prints different output each time
    // is not deterministic, and a "pass" would be luck.
    if outputs[0] != outputs[1] {
        emit_result("<kaze>", "fail", 0, Some("non-deterministic output: two runs produced different results"));
        emit_done(0, 1, 0, 0, false);
        return 0;
    }
    emit_result("<kaze>", "pass", 0, None);
    emit_done(1, 0, 0, 0, false);
    0
}

// ── Reporters ───────────────────────────────────────────────

fn color() -> bool {
    use std::io::IsTerminal as _;
    std::io::stdout().is_terminal() && std::env::var_os("NO_COLOR").is_none()
}

fn paint(s: &str, code: &str) -> String {
    if color() {
        format!("\x1b[{code}m{s}\x1b[0m")
    } else {
        s.to_string()
    }
}

fn report(files: &[FileResult], opts: &Options, elapsed: Duration) {
    match opts.reporter {
        Reporter::Pretty => report_pretty(files, elapsed),
        Reporter::Json => report_json(files, opts, elapsed),
        Reporter::Tap => report_tap(files),
        Reporter::Junit => report_junit(files),
    }
}

fn counts(files: &[FileResult]) -> (usize, usize, usize, usize) {
    let mut pass = 0;
    let mut fail = 0;
    let mut skip = 0;
    let mut blocked = 0;
    for f in files {
        for c in &f.cases {
            match c.status {
                CaseStatus::Pass => pass += 1,
                CaseStatus::Fail => fail += 1,
                CaseStatus::Skip => skip += 1,
                CaseStatus::Blocked => blocked += 1,
            }
        }
        // A file-level verdict with no failing case (timeout, crash, strict
        // test.only refusal) must still count, or the summary would say
        // "all tests passed" over a failed file.
        let case_fail = f.cases.iter().any(|c| c.status == CaseStatus::Fail);
        if f.status == FileStatus::Fail && !case_fail {
            fail += 1;
        }
        let case_blocked = f.cases.iter().any(|c| c.status == CaseStatus::Blocked);
        if f.status == FileStatus::Blocked && !case_blocked {
            blocked += 1;
        }
    }
    (pass, fail, skip, blocked)
}

fn report_pretty(files: &[FileResult], elapsed: Duration) {
    for f in files {
        let tag = match f.status {
            FileStatus::Pass => paint("PASS", "32"),
            FileStatus::Fail => paint("FAIL", "31"),
            FileStatus::Blocked => paint("BLOCKED", "33"),
        };
        let n = f.cases.len();
        println!(
            "{tag}  {} ({} test{}, {} ms)",
            f.file, n, if n == 1 { "" } else { "s" }, f.duration_ms
        );
        if let Some(reason) = &f.reason {
            println!("      {}", paint(reason, "90"));
        }
        for c in &f.cases {
            let (sym, code) = match c.status {
                CaseStatus::Pass => ("ok", "32"),
                CaseStatus::Fail => ("FAIL", "31"),
                CaseStatus::Skip => ("skip", "33"),
                CaseStatus::Blocked => ("blocked", "33"),
            };
            if c.status != CaseStatus::Pass {
                println!("      {} {} [{} ms]", paint(sym, code), c.name, c.duration_ms);
            }
            if let Some(err) = &c.error {
                for line in err.lines() {
                    println!("        {}", paint(line, "90"));
                }
            }
        }
    }
    let (pass, fail, skip, blocked) = counts(files);
    println!();
    println!(
        "{} file(s) · {} passed · {} failed · {} skipped · {} blocked · {} ms",
        files.len(),
        pass,
        fail,
        skip,
        blocked,
        elapsed.as_millis()
    );
    if fail == 0 && blocked == 0 {
        println!("{}", paint("all tests passed", "32"));
    }
}

fn report_json(files: &[FileResult], opts: &Options, elapsed: Duration) {
    let (pass, fail, skip, blocked) = counts(files);
    let file_json: Vec<serde_json::Value> = files
        .iter()
        .map(|f| {
            serde_json::json!({
                "file": f.file,
                "status": f.status.as_str(),
                "reason": f.reason,
                "durationMs": f.duration_ms,
                "cases": f.cases.iter().map(|c| serde_json::json!({
                    "name": c.name,
                    "status": c.status.as_str(),
                    "durationMs": c.duration_ms,
                    "error": c.error,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    let out = serde_json::json!({
        "ok": fail == 0 && !(opts.strict && blocked > 0),
        "tool": "sofuu test",
        "version": 1,
        "summary": {
            "files": files.len(),
            "passed": pass,
            "failed": fail,
            "skipped": skip,
            "blocked": blocked,
            "strict": opts.strict,
            "durationMs": elapsed.as_millis(),
        },
        "files": file_json,
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap_or_else(|_| "{}".into()));
}

fn report_tap(files: &[FileResult]) {
    println!("TAP version 13");
    let total: usize = files.iter().map(|f| f.cases.len().max(if f.cases.is_empty() { 1 } else { 0 })).sum();
    println!("1..{total}");
    let mut n = 0;
    for f in files {
        if f.cases.is_empty() {
            n += 1;
            match f.status {
                FileStatus::Pass => println!("ok {n} - {} (no tests)", f.file),
                FileStatus::Fail => {
                    println!("not ok {n} - {}", f.file);
                    if let Some(r) = &f.reason {
                        for line in r.lines() {
                            println!("# {}", line);
                        }
                    }
                }
                FileStatus::Blocked => println!("ok {n} - {} # SKIP BLOCKED: {}", f.file, f.reason.clone().unwrap_or_default()),
            }
            continue;
        }
        for c in &f.cases {
            n += 1;
            match c.status {
                CaseStatus::Pass => println!("ok {n} - {}", c.name),
                CaseStatus::Skip => println!("ok {n} - {} # SKIP", c.name),
                CaseStatus::Blocked => println!("ok {n} - {} # SKIP BLOCKED: {}", c.name, c.error.clone().unwrap_or_default()),
                CaseStatus::Fail => {
                    println!("not ok {n} - {}", c.name);
                    if let Some(e) = &c.error {
                        for line in e.lines() {
                            println!("# {}", line);
                        }
                    }
                }
            }
        }
    }
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn report_junit(files: &[FileResult]) {
    let (pass, fail, skip, blocked) = counts(files);
    println!("<?xml version=\"1.0\" encoding=\"UTF-8\"?>");
    println!(
        "<testsuites tests=\"{}\" failures=\"{}\" skipped=\"{}\">",
        pass + fail + skip + blocked,
        fail,
        skip + blocked
    );
    for f in files {
        let failures = f.cases.iter().filter(|c| c.status == CaseStatus::Fail).count();
        let skipped = f.cases.iter().filter(|c| matches!(c.status, CaseStatus::Skip | CaseStatus::Blocked)).count();
        println!(
            "  <testsuite name=\"{}\" tests=\"{}\" failures=\"{}\" skipped=\"{}\" time=\"{:.3}\">",
            xml_escape(&f.file),
            f.cases.len(),
            failures,
            skipped,
            f.duration_ms as f64 / 1000.0
        );
        for c in &f.cases {
            println!(
                "    <testcase classname=\"{}\" name=\"{}\" time=\"{:.3}\">",
                xml_escape(&f.file),
                xml_escape(&c.name),
                c.duration_ms as f64 / 1000.0
            );
            match c.status {
                CaseStatus::Fail => {
                    println!("      <failure message=\"failed\">{}</failure>", xml_escape(c.error.as_deref().unwrap_or("")));
                }
                CaseStatus::Skip => println!("      <skipped message=\"skipped\"/>"),
                CaseStatus::Blocked => println!("      <skipped message=\"BLOCKED: {}\"/>", xml_escape(c.error.as_deref().unwrap_or(""))),
                CaseStatus::Pass => {}
            }
            println!("    </testcase>");
        }
        println!("  </testsuite>");
    }
    println!("</testsuites>");
}

// ── Tests ───────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_matches_test_and_spec_suffixes() {
        assert!(is_test_file(Path::new("a/b/x.test.js")));
        assert!(is_test_file(Path::new("x.spec.ts")));
        assert!(is_test_file(Path::new("x.test.kaze")));
        assert!(!is_test_file(Path::new("x.js")));
        assert!(!is_test_file(Path::new("test.js")));
    }

    #[test]
    fn worker_markers_are_parsed_into_a_verdict() {
        let stdout = concat!(
            "__SOFUU_TEST__ {\"event\":\"result\",\"name\":\"adds\",\"status\":\"pass\",\"durationMs\":1}\n",
            "__SOFUU_TEST__ {\"event\":\"done\",\"passed\":1,\"failed\":0,\"skipped\":0,\"blocked\":0,\"only\":false}\n"
        );
        let opts = Options::default();
        let r = parse_worker("x.test.js", stdout, "", false, None, &opts);
        assert_eq!(r.status, FileStatus::Pass);
        assert_eq!(r.cases.len(), 1);
    }

    #[test]
    fn a_missing_done_marker_is_a_failure_not_a_pass() {
        let stdout = "__SOFUU_TEST__ {\"event\":\"result\",\"name\":\"adds\",\"status\":\"pass\",\"durationMs\":1}\n";
        let opts = Options::default();
        let r = parse_worker("x.test.js", stdout, "", false, None, &opts);
        assert_eq!(r.status, FileStatus::Fail);
    }

    #[test]
    fn blocked_is_never_counted_as_pass() {
        let stdout = concat!(
            "__SOFUU_TEST__ {\"event\":\"result\",\"name\":\"ui\",\"status\":\"blocked\",\"durationMs\":0,\"error\":\"E_TEST_UNAVAILABLE\"}\n",
            "__SOFUU_TEST__ {\"event\":\"done\",\"passed\":0,\"failed\":0,\"skipped\":0,\"blocked\":1,\"only\":false}\n"
        );
        let opts = Options::default();
        let r = parse_worker("x.test.js", stdout, "", false, None, &opts);
        assert_eq!(r.status, FileStatus::Blocked);
    }

    #[test]
    fn strict_refuses_test_only() {
        let stdout = concat!(
            "__SOFUU_TEST__ {\"event\":\"result\",\"name\":\"a\",\"status\":\"pass\",\"durationMs\":0}\n",
            "__SOFUU_TEST__ {\"event\":\"done\",\"passed\":1,\"failed\":0,\"skipped\":0,\"blocked\":0,\"only\":true}\n"
        );
        let mut opts = Options::default();
        opts.strict = true;
        let r = parse_worker("x.test.js", stdout, "", false, None, &opts);
        assert_eq!(r.status, FileStatus::Fail);
    }

    #[test]
    fn shuffle_is_seeded_and_deterministic() {
        let mut a: Vec<u32> = (0..20).collect();
        let mut b = a.clone();
        shuffle(&mut a, 7);
        shuffle(&mut b, 7);
        assert_eq!(a, b);
        assert_ne!(a, (0..20).collect::<Vec<_>>());
    }

    #[test]
    fn env_directives_are_parsed_from_the_header() {
        let dir = std::env::temp_dir().join(format!("sofuu-test-env-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("x.test.js");
        std::fs::write(
            &path,
            "// sofuu-test-env: A=1, B=two\nconst x = 1;\n// sofuu-test-env: C=3\n",
        )
        .unwrap();
        let got = file_env_directives(&path);
        let want = vec![
            ("A".to_string(), "1".to_string()),
            ("B".to_string(), "two".to_string()),
            ("C".to_string(), "3".to_string()),
        ];
        assert_eq!(got, want);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn stats_probe_returns_real_numbers() {
        let json: serde_json::Value = serde_json::from_str(&test_stats_json()).expect("valid json");
        assert!(json.get("fds").and_then(|v| v.as_u64()).unwrap_or(0) > 0);
        assert!(json.get("footprintMb").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0);
    }
}
