//! `sofuu-emu` companion binary.
//!
//! `sofuu-core` (and tests) drive it over JSON so the shipped CLI never links
//! the emulator. Commands:
//!
//! ```text
//! sofuu-emu profiles [--json]
//! sofuu-emu render   --job job.json [--mode clean|annotated|filmstrip]
//!                    [--out shot.png] [--audit-json audit.json] [--fail-on-error]
//! sofuu-emu render   --job -            # read the job from stdin
//! sofuu-emu serve                       # JSON-lines render server
//! ```

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use sofuu_emu::screenshot::{run_job, CaptureMode, RenderJob};

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(code) => code,
        Err(err) => {
            eprintln!("sofuu-emu: {err}");
            ExitCode::from(1)
        }
    }
}

fn run(args: &[String]) -> Result<ExitCode, String> {
    let Some(command) = args.first().map(String::as_str) else {
        print_help();
        return Ok(ExitCode::SUCCESS);
    };
    match command {
        "profiles" | "list" => {
            if args.iter().any(|a| a == "--json") {
                println!("{}", sofuu_emu::profiles_json());
            } else {
                for profile in sofuu_emu::profiles() {
                    println!("{} ({})", profile.name, profile.id);
                    for device in &profile.devices {
                        println!(
                            "  {:<22} {:>4}x{:<4} @{:.1}x{}",
                            device.id,
                            device.width as i32,
                            device.height as i32,
                            device.scale,
                            if device.is_touch(&profile) { "  touch" } else { "" }
                        );
                    }
                }
            }
            Ok(ExitCode::SUCCESS)
        }
        "render" | "snapshot" | "audit" => render(args),
        "verify" => verify(args),
        "serve" => serve(),
        "--help" | "-h" | "help" => {
            print_help();
            Ok(ExitCode::SUCCESS)
        }
        "--version" | "-V" | "version" => {
            println!("sofuu-emu {}", sofuu_emu::VERSION);
            Ok(ExitCode::SUCCESS)
        }
        other => Err(format!(
            "unknown command `{other}` (try `profiles`, `render`, `verify`, `serve`)"
        )),
    }
}

fn verify(args: &[String]) -> Result<ExitCode, String> {
    let mut job_path: Option<String> = None;
    let mut auto_fix = false;
    let mut max_attempts: Option<u32> = None;
    let mut out: Option<String> = None;
    let mut annotated_out: Option<String> = None;
    let mut backend_req: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--job" | "--input" | "-j" => {
                i += 1;
                job_path = Some(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--job needs a path (or `-`)".to_string())?,
                );
            }
            "--auto-fix" => auto_fix = true,
            "--repair-contract" => {}
            "--max-attempts" | "--attempts" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| "--max-attempts needs a number".to_string())?;
                max_attempts = Some(value.parse::<u32>().map_err(|_| {
                    format!("invalid --max-attempts `{value}` (expected 1..=5)")
                })?);
            }
            "--out" | "-o" => {
                i += 1;
                out = Some(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--out needs a path".to_string())?,
                );
            }
            "--annotated-out" => {
                i += 1;
                annotated_out = Some(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--annotated-out needs a path".to_string())?,
                );
            }
            "--backend" | "-b" => {
                i += 1;
                backend_req = Some(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| {
                            "--backend needs auto|software|metal|egl|wgl|vulkan".to_string()
                        })?,
                );
            }
            "--help" | "-h" => {
                print_help();
                return Ok(ExitCode::SUCCESS);
            }
            other => return Err(format!("unknown verify flag `{other}`")),
        }
        i += 1;
    }
    let Some(job_path) = job_path else {
        return Err("verify needs --job <path|->".to_string());
    };
    let text = if job_path == "-" {
        std::io::read_to_string(std::io::stdin()).map_err(|e| format!("read stdin: {e}"))?
    } else {
        std::fs::read_to_string(&job_path).map_err(|e| format!("{job_path}: {e}"))?
    };
    let mut job: sofuu_emu::VerifyJob =
        serde_json::from_str(&text).map_err(|e| format!("verify job: {e}"))?;
    if auto_fix {
        job.auto_fix = true;
    }
    if max_attempts.is_some() {
        job.max_attempts = max_attempts;
    }
    if out.is_some() {
        job.out = out;
    }
    if annotated_out.is_some() {
        job.annotated_out = annotated_out;
    }
    if let Some(req) = backend_req {
        sofuu_emu::gpu::set_requested(&req)?;
    }
    let report = sofuu_emu::verify_contract(job)?;
    sofuu_emu::reset_job_arena();
    println!("{}", report.to_json());
    if report.ok {
        Ok(ExitCode::SUCCESS)
    } else {
        Ok(ExitCode::from(2))
    }
}

fn render(args: &[String]) -> Result<ExitCode, String> {
    let mut job_path: Option<String> = None;
    let mut out: Option<PathBuf> = None;
    let mut audit_json: Option<PathBuf> = None;
    let mut mode: Option<CaptureMode> = None;
    let mut fail_on_error = false;
    let mut strict = false;
    let mut backend_req: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--job" | "--input" | "-j" => {
                i += 1;
                job_path = Some(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--job needs a path (or `-`)".to_string())?,
                );
            }
            "--out" | "-o" => {
                i += 1;
                out = Some(PathBuf::from(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--out needs a path".to_string())?,
                ));
            }
            "--audit-json" => {
                i += 1;
                audit_json = Some(PathBuf::from(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--audit-json needs a path".to_string())?,
                ));
            }
            "--mode" | "-m" => {
                i += 1;
                let value = args
                    .get(i)
                    .ok_or_else(|| "--mode needs clean|annotated|filmstrip".to_string())?;
                mode = Some(CaptureMode::parse(value)?);
            }
            "--fail-on-error" => fail_on_error = true,
            "--strict" => {
                strict = true;
                fail_on_error = true;
            }
            "--backend" | "-b" => {
                i += 1;
                backend_req = Some(
                    args.get(i)
                        .cloned()
                        .ok_or_else(|| "--backend needs auto|software|metal|egl|wgl|vulkan".to_string())?,
                );
            }
            "--help" | "-h" => {
                print_help();
                return Ok(ExitCode::SUCCESS);
            }
            other => return Err(format!("unknown render flag `{other}`")),
        }
        i += 1;
    }
    let Some(job_path) = job_path else {
        return Err("render needs --job <path|->".to_string());
    };
    let text = if job_path == "-" {
        std::io::read_to_string(std::io::stdin())
            .map_err(|e| format!("read stdin: {e}"))?
    } else {
        std::fs::read_to_string(&job_path).map_err(|e| format!("{job_path}: {e}"))?
    };
    let mut job = RenderJob::from_json(&text)?;
    if let Some(mode) = mode {
        job.mode = mode;
    }
    if out.is_some() {
        job.out = out.map(|p| p.display().to_string());
    }
    if audit_json.is_some() {
        job.audit_json = audit_json.map(|p| p.display().to_string());
    }
    job.fail_on_error |= fail_on_error;
    job.strict |= strict;
    if let Some(req) = backend_req {
        job.backend = Some(req);
    }

    let errors = job.fail_on_error;
    let captured = run_job(job)?;
    sofuu_emu::reset_job_arena();
    println!("{}", captured.to_json());
    if (errors && captured.audit.has_errors()) || captured.strict_failed() {
        Ok(ExitCode::from(2))
    } else {
        Ok(ExitCode::SUCCESS)
    }
}

fn serve() -> Result<ExitCode, String> {
    use std::sync::atomic::Ordering;
    let idle_secs = std::env::var("SOFUU_EMU_IDLE_EXIT_SECS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(30);
    LAST_ACTIVITY.store(now_secs(), Ordering::Relaxed);
    if idle_secs > 0 {
        /* EOF on stdin is the primary exit. This watchdog only exists so a
         * host that crashes cannot leave the companion (and its font mmap)
         * resident forever — the 2026-12-11 incident class. */
        std::thread::spawn(move || loop {
            std::thread::sleep(std::time::Duration::from_secs(1));
            let idle = now_secs().saturating_sub(LAST_ACTIVITY.load(Ordering::Relaxed));
            if idle >= idle_secs {
                eprintln!("sofuu-emu: idle exit after {idle}s");
                std::process::exit(0);
            }
        });
    }
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(line) => line,
            Err(err) => return Err(format!("read stdin: {err}")),
        };
        LAST_ACTIVITY.store(now_secs(), Ordering::Relaxed);
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if line == "ping" {
            let _ = writeln!(stdout, "{{\"ok\":true,\"version\":\"{}\"}}", sofuu_emu::VERSION);
            let _ = stdout.flush();
            continue;
        }
        if line == "profiles" {
            let _ = writeln!(stdout, "{}", sofuu_emu::profiles_json());
            let _ = stdout.flush();
            continue;
        }
        let response = match RenderJob::from_json(line).and_then(run_job) {
            Ok(captured) => serde_json::json!({ "ok": true, "capture": captured }),
            Err(err) => serde_json::json!({ "ok": false, "error": err }),
        };
        let _ = writeln!(stdout, "{response}");
        let _ = stdout.flush();
        // CA4: release per-job scratch before the next job; purge(Warn|Critical)
        // decommits its warm chunk if pressure arrives while idle.
        sofuu_emu::reset_job_arena();
        enforce_self_guard();
        LAST_ACTIVITY.store(now_secs(), Ordering::Relaxed);
    }
    Ok(ExitCode::SUCCESS)
}

/// Unix seconds since process start; only deltas are compared.
fn now_secs() -> u64 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START.get_or_init(std::time::Instant::now).elapsed().as_secs()
}

static LAST_ACTIVITY: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// U3 self-guard: a companion that outlives its own budget stops itself
/// instead of becoming the leak the host has to hunt. The host also watches
/// the same PID, so this is the second line of defence, not the only one.
fn enforce_self_guard() {
    let Some(cap) = emu_self_cap_bytes() else {
        return;
    };
    let Some(bytes) = self_footprint_bytes() else {
        return;
    };
    if bytes > cap {
        eprintln!(
            "sofuu-emu: E_UI_MEM_BUDGET: {} B > {} B cap; exiting",
            bytes, cap
        );
        std::process::exit(1);
    }
}

/// `SOFUU_EMU_MEM_BUDGET_MB` (published by the host) or the 512 MiB default.
fn emu_self_cap_bytes() -> Option<u64> {
    if std::env::var_os("SOFUU_EMU_NO_WATCHDOG").is_some() {
        return None;
    }
    let mb = std::env::var("SOFUU_EMU_MEM_BUDGET_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|mb| *mb >= 1)
        .unwrap_or(512);
    Some(mb * 1024 * 1024)
}

#[cfg(target_os = "macos")]
fn self_footprint_bytes() -> Option<u64> {
    // libproc's `proc_pid_rusage` reports `ri_phys_footprint`, the same number
    // the coordinator's watchdog enforces, so the self-guard agrees with it.
    let mut info = [0u64; 64];
    // SAFETY: buffer is 64 u64s (512 B), larger than RUSAGE_INFO_V4's prefix;
    // the call writes only within its documented flavor size.
    let rc = unsafe {
        proc_pid_rusage(
            std::process::id() as i32,
            RUSAGE_INFO_V4,
            info.as_mut_ptr() as *mut std::ffi::c_void,
        )
    };
    if rc != 0 {
        return None;
    }
    // RUSAGE_INFO_V4 layout: ri_uuid(2 words) + 5 u64 counters, then
    // ri_phys_footprint at index 8.
    Some(info[8])
}

#[cfg(target_os = "macos")]
const RUSAGE_INFO_V4: i32 = 4;

#[cfg(target_os = "macos")]
extern "C" {
    fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut std::ffi::c_void) -> i32;
}

#[cfg(not(target_os = "macos"))]
fn self_footprint_bytes() -> Option<u64> {
    let body = std::fs::read_to_string("/proc/self/status").ok()?;
    for line in body.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.trim().trim_end_matches(" kB").trim().parse::<u64>().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn print_help() {
    println!(
        "sofuu-emu {version}\n\
         \n\
         USAGE:\n\
         \x20 sofuu-emu profiles [--json]\n\
         \x20 sofuu-emu render --job <job.json|-> [--mode clean|annotated|filmstrip]\n\
         \x20                    [--out shot.png] [--audit-json audit.json] [--fail-on-error]\n\
         \x20                    [--strict] [--backend auto|software|metal|egl|wgl|vulkan]\n\
         \x20 sofuu-emu verify --job <job.json|-> [--auto-fix] [--max-attempts 1..5]\n\
         \x20                    [--repair-contract] [--out shot.png]\n\
         \x20                    [--annotated-out shot.annotated.png]\n\
         \x20                    [--backend auto|software|metal|egl|wgl|vulkan]\n\
         \x20 sofuu-emu serve\n\
         \n\
         A render job is JSON:\n\
         \x20 {{ \"config\": {{ \"platform\": \"ios\", \"device\": \"iphone-16-pro\" }},\n\
         \x20   \"app\": <Scene>, \"mode\": \"annotated\", \"out\": \"/tmp/shot.png\" }}\n\
         \n\
         Exit codes: 0 success, 1 bad job/IO, 2 audit errors with --fail-on-error/--strict or failed verify contract.",
        version = sofuu_emu::VERSION
    );
}
