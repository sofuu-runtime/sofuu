//! `sofuu-emu` — zero-OS UI emulator shell, geometric audit and AI-agent
//! screenshot engine.
//!
//! The crate is deliberately standalone: it links `sofuu-ui` only, never a
//! windowing toolkit or a GPU backend. That lets `sofuu-core` shell out to the
//! companion `sofuu-emu` binary for headless captures without taking a static
//! dependency on the GPU stack.
//!
//! | module | responsibility |
//! | :--- | :--- |
//! | [`profiles`] | five platform profiles + 19 device presets |
//! | [`host`] | device chrome around an isolated app viewport |
//! | [`scenarios`] | backend-free scenario fixtures |
//! | [`audit`](sofuu_ui::audit) | geometry/contrast violations (`sofuu-ui`) |
//! | [`raster`] | deterministic software rasterizer for `DrawList` |
//! | [`annotate`] | numbered boxes, violation callouts, labels |
//! | [`screenshot`] | `clean` / `annotated` / `filmstrip` PNG + audit JSON |

pub mod annotate;
pub mod gpu;
pub mod host;
pub mod profiles;
pub mod scenarios;
pub mod screenshot;
pub mod verify;

/// `ui-contract-v1` emulator code namespace (single source of truth).
pub mod codes {
    pub use crate::gpu::{E_EMU_LIBGPU_LOAD, W_EMU_SOFTWARE_FALLBACK};
    pub use crate::verify::{E_EMU_REPAIR_CYCLE, E_EMU_RETRY_EXHAUSTED};

    /// Writing / producing the audit artifact failed.
    pub const E_EMU_AUDIT_FAILED: &str = "E_EMU_AUDIT_FAILED";
    /// A capture reported stale hit-test regions (frame id mismatch).
    pub const E_EMU_FRAME_STALE: &str = "E_EMU_FRAME_STALE";
}

// The software rasterizer is shared with `sofuu-gpu`'s headless fallback.
pub use sofuu_raster::{image, raster};

pub use host::{EmulatorConfig, EmulatorHost, ShellAction};
pub use image::RgbaImage;
pub use profiles::{
    profiles, resolve, ChromeStyle, DeviceGeometry, DevicePreset, NavBar, Orientation,
    PlatformProfile, PunchHole,
};
pub use raster::{rasterize, rasterize_into, RasterStats, Transform};
pub use scenarios::{Scenario, ScenarioSet};
pub use screenshot::{
    capture, capture_filmstrip, capture_patched, render_frame, render_frame_patched, run_job,
    CaptureMode, Captured, FilmstripTile, FrameShot, RenderJob, RenderTileJob, ScrollAction,
    ShotOptions,
};
pub use verify::{
    run_repair_loop, verify_contract, verify_job_json, AttemptEvaluation, AttemptTrace, LoopOutcome,
    VerifyJob, VerifyReport,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// CA4: per-job retained scratch arena for `sofuu-emu serve` (account `Emu`).
/// `new_shared` subscribes it to `sofuu_alloc::purge(Warn|Critical)`, so the
/// warm chunk is decommitted on memory pressure; `serve` resets it after each
/// render job via [`reset_job_arena`].
fn job_arena() -> &'static std::sync::Arc<sofuu_alloc::SofuuArena> {
    static ARENA: std::sync::OnceLock<std::sync::Arc<sofuu_alloc::SofuuArena>> =
        std::sync::OnceLock::new();
    ARENA.get_or_init(|| {
        sofuu_alloc::SofuuArena::new_shared(
            1024 * 1024,
            sofuu_alloc::ArenaMode::RetainOneChunk,
            sofuu_alloc::account::MemoryAccount::global(sofuu_alloc::AccountId::Emu),
        )
    })
}

static JOB_ARENA_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Run one job's transient scratch on the retained arena. The arena is reset
/// before the closure starts; callers must not retain any `ArenaBuf` after it
/// returns.
pub fn with_job_arena<R>(f: impl FnOnce(&sofuu_alloc::SofuuArena) -> R) -> R {
    let _guard = JOB_ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the mutex serializes scopes, and the previous scope's ArenaBufs
    // were dropped before it returned.
    unsafe { job_arena().reset_shared() };
    f(job_arena())
}

/// Drop one job's scratch (serve calls this after every response and drains
/// render commands call it after each job).
pub fn reset_job_arena() {
    let _guard = JOB_ARENA_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: no ArenaBuf from an in-flight scope is live here.
    unsafe { job_arena().reset_shared() };
}

/// JSON manifest of every profile, device preset and audit default.
///
/// Used by `sofuu-emu profiles` and by MCP tool discovery so agents can pick a
/// valid `platform` + `device` pair without guessing.
pub fn profiles_json() -> String {
    #[derive(serde::Serialize)]
    struct Manifest {
        version: &'static str,
        profiles: Vec<PlatformProfile>,
    }
    serde_json::to_string_pretty(&Manifest {
        version: VERSION,
        profiles: profiles(),
    })
    .unwrap_or_else(|_| "{}".to_string())
}

/// Render a serialized [`RenderJob`] and return the serialized [`Captured`]
/// metadata. Convenience for FFI/dynamic bridges.
pub fn render_job_json(job_json: &str) -> Result<String, String> {
    let job = RenderJob::from_json(job_json)?;
    let captured = run_job(job)?;
    Ok(captured.to_json())
}
