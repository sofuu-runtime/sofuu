//! cma_footprint — resident-set delta for a 50k-record CMA brain.
//!
//! The heavy-load gate asks whether the MS2 flattening actually shrinks the
//! live graph, not just the snapshot. This example builds the SAME corpus
//! through the public `Cma` API in any checkout, so the current tree and a
//! pre-MS2 worktree can be compared with one command each:
//!
//! ```text
//! cargo run --release -p sofuu-core --example cma_footprint
//! git worktree add /tmp/sofuu-head HEAD
//! cp crates/sofuu-core/examples/cma_footprint.rs /tmp/sofuu-head/crates/sofuu-core/examples/
//! (cd /tmp/sofuu-head && cargo run --release -p sofuu-core --example cma_footprint)
//! ```
//!
//! Output: `RSS_DELTA_BYTES <n> RECORDS <n> DIM <n>` plus an `ACCOUNTED`
//! line in trees that have the MS2 receipt. Probe with no external process
//! sampling: the example samples its OWN resident size before and after the
//! ingest, so disk/JS/segment work cannot hide the graph's footprint.

use sofuu_core::domains::memory::cma::Cma;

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

fn main() {
    let n: usize = std::env::var("SOFUU_FOOTPRINT_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50_000);
    let dim: usize = std::env::var("SOFUU_FOOTPRINT_DIM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    /* One insert per unique text; the fuzzy near-dup gate is a full graph
     * search and would dominate build time without changing the resident
     * graph (every vector is distinct). */
    std::env::set_var("SOFUU_BRAIN_DUP_GATE", "0");

    let base = rss_bytes();
    let mut cma = Cma::new(dim);
    let mut vec = vec![0.0f32; dim];
    for i in 0..n {
        for (d, slot) in vec.iter_mut().enumerate() {
            *slot = (((i * 31 + d * 17) % 1009) as f32) / 1009.0;
        }
        let text = format!(
            "footprint record {i}: user prefers option {} for project {} while reviewing memory stability and retention behaviour",
            i % 23,
            i % 97
        );
        let id = cma.remember(&vec, &text, "user", 0);
        assert!(id >= 0, "remember failed at {i}");
    }
    std::hint::black_box(&cma);
    let after = rss_bytes();
    println!(
        "RSS_DELTA_BYTES {} RECORDS {} DIM {}",
        after.saturating_sub(base),
        cma.len(),
        dim
    );
    println!(
        "ACCOUNTED resident={} legacy={} bytes",
        cma.resident_bytes(),
        cma.legacy_resident_estimate()
    );
    /* The plan's heavy gate names the HNSW index separately from the CMA
     * record store: this pair isolates MS2.1's flat arenas from the text
     * dedup that MS2.3 reports on the ACCOUNTED line. */
    let hnsw_now = cma.index.resident_bytes();
    let hnsw_old = cma.index.legacy_resident_estimate();
    println!(
        "HNSW resident={} legacy={} reduction_pct={:.1}",
        hnsw_now,
        hnsw_old,
        100.0 * (1.0 - hnsw_now as f64 / hnsw_old.max(1) as f64)
    );
}
