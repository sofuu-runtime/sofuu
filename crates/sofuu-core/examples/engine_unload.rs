//! engine_unload — does a local model release its resident memory on drop?
//!
//! The MS1.4 registry is only half a fix if an explicit `unloadModel()`
//! answers "1" while the engine's weight map and KV cache stay attributed to
//! the process. This harness loads ONE existing local GGUF through the public
//! `InferEngine` API, optionally runs a tiny greedy completion (which is what
//! allocates the KV/scratch high-water mark), drops the engine, and reports
//! the charged-footprint delta before/after. It repeats the load/drop cycle
//! `SOFUU_UNLOAD_CYCLES` times (default 2) so a stale pointer-keyed tile or an
//! exhausted repack budget from cycle 1 cannot hide behind a one-shot pass.
//! Nothing is downloaded; point it at a local model:
//!
//! ```text
//! SOFUU_UNLOAD_MODEL=~/Downloads/model.gguf \
//!   cargo run --release -p sofuu-core --example engine_unload
//! ```
//!
//! Exit status: 0 when the process returns to its baseline RSS within the
//! budget (default 32 MiB, `SOFUU_UNLOAD_BUDGET_MB`), 2 when no model path is
//! configured (BLOCKED — nothing was measured), 1 when memory was retained.

#[cfg(target_os = "macos")]
fn rss_bytes() -> usize {
    #[repr(C)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [u32; 4],
        system_time: [u32; 4],
        policy: i32,
        suspend_count: i32,
    }
    extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(task: u32, flavor: u32, info: *mut i32, count: *mut u32) -> i32;
    }
    const MACH_TASK_BASIC_INFO: u32 = 20;
    let mut info = MachTaskBasicInfo {
        virtual_size: 0,
        resident_size: 0,
        resident_size_max: 0,
        user_time: [0; 4],
        system_time: [0; 4],
        policy: 0,
        suspend_count: 0,
    };
    let mut count = (std::mem::size_of::<MachTaskBasicInfo>() / std::mem::size_of::<u32>()) as u32;
    let rc = unsafe {
        task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            &mut info as *mut _ as *mut i32,
            &mut count,
        )
    };
    if rc == 0 {
        info.resident_size as usize
    } else {
        0
    }
}

#[cfg(target_os = "linux")]
fn rss_bytes() -> usize {
    std::fs::read_to_string("/proc/self/statm")
        .ok()
        .and_then(|s| s.split_whitespace().nth(1)?.parse::<usize>().ok())
        .map(|pages| pages * 4096)
        .unwrap_or(0)
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
fn rss_bytes() -> usize {
    0
}

/// Physical footprint: the pages the OS charges to the process. On Darwin,
/// RSS also counts malloc's empty-but-reclaimable regions and mapped file
/// pages, so a clean unload can leave a high RSS while the footprint returns
/// to baseline. Report both; gate on the footprint.
#[cfg(target_os = "macos")]
fn footprint_bytes() -> usize {
    unsafe {
        let mut info: libc::rusage_info_v4 = std::mem::zeroed();
        let rc = libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            &mut info as *mut libc::rusage_info_v4 as *mut libc::rusage_info_t,
        );
        if rc == 0 {
            return info.ri_phys_footprint as usize;
        }
    }
    0
}

#[cfg(not(target_os = "macos"))]
fn footprint_bytes() -> usize {
    0
}

/// The leak metric: footprint when the platform exposes it, else RSS.
fn charge_bytes() -> usize {
    let f = footprint_bytes();
    if f > 0 { f } else { rss_bytes() }
}

/// Return free allocator pages to the OS so the measurement is not skewed by
/// malloc's arena high-water mark. Same calls the runtime's GC hook uses.
fn relieve_allocator() {
    #[cfg(target_os = "macos")]
    unsafe {
        extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut libc::c_void, goal: usize) -> usize;
        }
        malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    unsafe {
        libc::malloc_trim(0);
    }
}

fn main() {
    let Some(path) = std::env::var_os("SOFUU_UNLOAD_MODEL") else {
        eprintln!("BLOCKED: SOFUU_UNLOAD_MODEL is unset; no model weights were loaded");
        std::process::exit(2);
    };
    let budget_mb: usize = std::env::var("SOFUU_UNLOAD_BUDGET_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(32);
    let run_tokens: usize = std::env::var("SOFUU_UNLOAD_TOKENS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let cycles: usize = std::env::var("SOFUU_UNLOAD_CYCLES")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|n| *n > 0)
        .unwrap_or(2);
    let path = std::path::PathBuf::from(path);

    relieve_allocator();
    let base = charge_bytes();
    let mut retained = 0;
    for cycle in 1..=cycles {
        {
            let mut engine = match sofuu_core::infer::InferEngine::load(&path) {
                Ok(e) => e,
                Err(e) => {
                    eprintln!("BLOCKED: cannot load {}: {e}", path.display());
                    std::process::exit(2);
                }
            };
            let loaded = charge_bytes();
            let text = engine
                .generate(
                    "Reply with the single word: ok",
                    sofuu_core::infer::GenerateOptions {
                        max_tokens: run_tokens,
                        temperature: 0.0,
                        ..Default::default()
                    },
                )
                .unwrap_or_default();
            let used = charge_bytes();
            println!(
                "LOADED cycle={} base={} loaded={} used={} delta={} text={:?}",
                cycle,
                base,
                loaded,
                used,
                used.saturating_sub(base),
                text.chars().take(24).collect::<String>()
            );
        }
        // The engine's drop is the unload path. Two pressure cycles: the
        // first releases the tile arena, the second the pages freed by the
        // engine's own destructor (same calls sofuu.gc() makes).
        relieve_allocator();
        relieve_allocator();
        let after = charge_bytes();
        retained = after.saturating_sub(base);
        println!(
            "UNLOADED cycle={} base={} after={} retained={} rss_after={}",
            cycle,
            base,
            after,
            retained,
            rss_bytes()
        );
    }
    let budget = budget_mb * 1024 * 1024;
    println!(
        "FINAL cycles={} base={} retained={} budget={}",
        cycles, base, retained, budget
    );
    if retained > budget {
        println!("FAIL: retained {} B > budget {} B", retained, budget);
        std::process::exit(1);
    }
    println!("PASS");
    if let Ok(secs) = std::env::var("SOFUU_UNLOAD_SLEEP") {
        // Diagnostic hook for `vmmap`/`heap`: keep the process alive after
        // the unload so the retained regions can be attributed by name.
        println!("SLEEP pid={} secs={}", std::process::id(), secs);
        std::thread::sleep(std::time::Duration::from_secs(secs.parse().unwrap_or(10)));
    }
}
