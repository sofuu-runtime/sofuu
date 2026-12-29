//! `ui-contract-v1` GPU diagnostics and the fallible backend result contract.
//!
//! Every GPU backend reports failures through [`BackendError`] and returns a
//! [`FrameOutcome`] from `render`, so device loss, swapchain invalidation,
//! shader/atlas failures and unsupported primitives can never disappear
//! silently. Diagnostics serialize with the shared envelope defined in
//! `sofuu_ui::diagnostic`.

use serde::{Deserialize, Serialize};
use sofuu_ui::audit::Severity;
pub use sofuu_ui::diagnostic::{
    codes as ui_codes, severity_for_code, DiagnosticStage, UiDiagnostic, UI_CONTRACT_VERSION,
};

/// Shared `ui-contract-v1` diagnostic emitted by the GPU layer
/// (`E_GPU_*` / `W_GPU_*`).
pub type GpuDiagnostic = UiDiagnostic;

/// GPU-owned error / warning code namespace (single source of truth).
pub mod gpu_codes {
    pub const E_GPU_SWAPCHAIN: &str = "E_GPU_SWAPCHAIN";
    pub const E_GPU_DEVICE_LOST: &str = "E_GPU_DEVICE_LOST";
    pub const E_GPU_SHADER_COMPILE: &str = "E_GPU_SHADER_COMPILE";
    pub const E_GPU_ATLAS_UPLOAD: &str = "E_GPU_ATLAS_UPLOAD";
    pub const E_GPU_OOM: &str = "E_GPU_OOM";
    pub const E_GPU_UNSUPPORTED_BACKEND: &str = "E_GPU_UNSUPPORTED_BACKEND";
    pub const E_GPU_FATAL: &str = "E_GPU_FATAL";
    pub const W_GPU_EFFECT_BYPASSED: &str = "W_GPU_EFFECT_BYPASSED";
    pub const W_GPU_UNSUPPORTED_PRIMITIVE: &str = "W_GPU_UNSUPPORTED_PRIMITIVE";
    pub const W_GPU_BACKEND_DOWNGRADED: &str = "W_GPU_BACKEND_DOWNGRADED";
    pub const W_GPU_BLUR_CACHE_PURGED: &str = "W_GPU_BLUR_CACHE_PURGED";
    pub const W_GPU_TEXTURE_CACHE_EVICTED: &str = "W_GPU_TEXTURE_CACHE_EVICTED";
}

/// Result of one present/render call.
#[derive(Clone, Debug, PartialEq)]
pub enum FrameOutcome {
    /// The frame was rendered and presented.
    Presented { frame_ms: f32 },
    /// Nothing was drawn, by design (e.g. a 0x0 / minimized window).
    SkippedUnchanged,
    /// The frame recovered from a transient failure and presented.
    Recovered { warnings: Vec<GpuDiagnostic> },
}

/// Typed failure reported by a GPU backend.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BackendError {
    /// Swapchain/surface out of date; rebuild and re-render (max 2 retries).
    SwapchainOutOfDate,
    /// Logical device lost; recreate once, then downgrade or fail (max 1 retry).
    DeviceLost(String),
    /// Shader module/pipeline compilation failed.
    ShaderCompile(String),
    /// Glyph/emoji atlas upload failed.
    AtlasUploadFailed(String),
    /// VRAM / descriptor / staging exhaustion.
    ResourceExhausted(String),
    /// A primitive the backend cannot draw (e.g. a non-icon sprite until the
    /// image-atlas pass exists).
    UnsupportedPrimitive { kind: &'static str, detail: String },
    /// Unrecoverable error.
    Fatal(String),
}

impl BackendError {
    /// `ui-contract-v1` code for this failure.
    pub fn code(&self) -> &'static str {
        use gpu_codes::*;
        match self {
            BackendError::SwapchainOutOfDate => E_GPU_SWAPCHAIN,
            BackendError::DeviceLost(_) => E_GPU_DEVICE_LOST,
            BackendError::ShaderCompile(_) => E_GPU_SHADER_COMPILE,
            BackendError::AtlasUploadFailed(_) => E_GPU_ATLAS_UPLOAD,
            BackendError::ResourceExhausted(_) => E_GPU_OOM,
            BackendError::UnsupportedPrimitive { .. } => W_GPU_UNSUPPORTED_PRIMITIVE,
            BackendError::Fatal(_) => E_GPU_FATAL,
        }
    }

    /// Human/model-readable detail.
    pub fn detail(&self) -> String {
        match self {
            BackendError::SwapchainOutOfDate => "swapchain is out of date".to_string(),
            BackendError::DeviceLost(msg) => format!("GPU device lost: {msg}"),
            BackendError::ShaderCompile(msg) => format!("shader compilation failed: {msg}"),
            BackendError::AtlasUploadFailed(msg) => format!("atlas upload failed: {msg}"),
            BackendError::ResourceExhausted(msg) => format!("GPU resource exhausted: {msg}"),
            BackendError::UnsupportedPrimitive { kind, detail } => {
                format!("unsupported primitive `{kind}`: {detail}")
            }
            BackendError::Fatal(msg) => format!("fatal GPU error: {msg}"),
        }
    }

    pub fn severity(&self) -> Severity {
        severity_for_code(self.code())
    }

    /// Whether the loop may retry the operation.
    pub fn retryable(&self) -> bool {
        matches!(
            self,
            BackendError::SwapchainOutOfDate
                | BackendError::DeviceLost(_)
                | BackendError::ResourceExhausted(_)
                | BackendError::AtlasUploadFailed(_)
        )
    }

    /// Maximum retries per the degradation ladder (master plan GPU-REL-3).
    pub fn max_retries(&self) -> u32 {
        match self {
            BackendError::SwapchainOutOfDate => 2,
            BackendError::DeviceLost(_)
            | BackendError::ResourceExhausted(_)
            | BackendError::AtlasUploadFailed(_) => 1,
            _ => 0,
        }
    }

    pub fn is_fatal(&self) -> bool {
        matches!(self, BackendError::Fatal(_))
    }

    /// Convert into the shared `ui-contract-v1` diagnostic envelope.
    pub fn to_diagnostic(&self) -> GpuDiagnostic {
        GpuDiagnostic::new(
            DiagnosticStage::Gpu,
            self.code(),
            self.severity(),
            String::new(),
            self.detail(),
        )
        .with_retryable(self.retryable())
    }

    /// Classify a backend message string into a typed [`BackendError`].
    pub fn classify(message: impl Into<String>) -> Self {
        let message: String = message.into();
        let lower = message.to_ascii_lowercase();
        if lower.contains("device_lost")
            || lower.contains("device lost")
            || lower.contains("context lost")
            || lower.contains("context_lost")
        {
            BackendError::DeviceLost(message)
        } else if lower.contains("out_of_date")
            || lower.contains("out of date")
            || lower.contains("swapchain")
        {
            BackendError::SwapchainOutOfDate
        } else if lower.contains("out of memory")
            || lower.contains("out_of_memory")
            || lower.contains("exhausted")
            || lower.contains("oom")
        {
            BackendError::ResourceExhausted(message)
        } else if lower.contains("shader")
            || lower.contains("pipeline")
            || lower.contains("compile")
        {
            BackendError::ShaderCompile(message)
        } else if lower.contains("atlas") {
            BackendError::AtlasUploadFailed(message)
        } else {
            BackendError::Fatal(message)
        }
    }
}

/// Certification tier for a GPU UI backend (GPU-REL-4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BackendTier {
    /// Certified locally / in CI (macOS Metal, macOS CGL GL 3.3, headless
    /// offscreen `libsofuu_gpu`, MoltenVK when installed).
    Tier1,
    /// Code-complete, awaiting hardware certification under REM5 (Linux
    /// Wayland/X11, Windows Win32/WGL/Vulkan, Android ARM64 EGL, windowed
    /// Vulkan, AT-SPI trace).
    Tier2,
}

impl BackendTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            BackendTier::Tier1 => "tier1",
            BackendTier::Tier2 => "tier2",
        }
    }
}

/// Certification tier for a GPU backend name (`metal`, `gl`, `gles`, `egl`,
/// `wgl`, `vulkan`, `software`).
pub fn backend_tier(backend_name: &str) -> BackendTier {
    match backend_name {
        "metal" | "gl" | "software" => BackendTier::Tier1,
        // MoltenVK on macOS is certified locally when installed.
        "vulkan" if cfg!(target_os = "macos") => BackendTier::Tier1,
        "vulkan" | "egl" | "gles" | "wgl" => BackendTier::Tier2,
        _ => BackendTier::Tier2,
    }
}

/// Build a `ui-contract-v1` warning diagnostic in the `gpu` stage.
pub fn gpu_warning(code: &str, detail: impl Into<String>) -> GpuDiagnostic {
    let detail = detail.into();
    GpuDiagnostic::new(
        DiagnosticStage::Gpu,
        code,
        severity_for_code(code),
        String::new(),
        detail,
    )
    .with_retryable(false)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_error_codes_and_retry_budgets_match_the_contract() {
        assert_eq!(BackendError::SwapchainOutOfDate.code(), "E_GPU_SWAPCHAIN");
        assert_eq!(BackendError::SwapchainOutOfDate.max_retries(), 2);
        assert!(BackendError::SwapchainOutOfDate.retryable());
        assert_eq!(
            BackendError::DeviceLost("lost".into()).code(),
            "E_GPU_DEVICE_LOST"
        );
        assert_eq!(BackendError::DeviceLost("lost".into()).max_retries(), 1);
        assert_eq!(
            BackendError::ShaderCompile("bad".into()).code(),
            "E_GPU_SHADER_COMPILE"
        );
        let atlas_err = BackendError::AtlasUploadFailed("bad".into());
        assert_eq!(atlas_err.code(), "E_GPU_ATLAS_UPLOAD");
        assert!(atlas_err.retryable());
        assert_eq!(atlas_err.max_retries(), 1);
        assert_eq!(
            BackendError::ResourceExhausted("vram".into()).code(),
            "E_GPU_OOM"
        );
        assert_eq!(
            BackendError::UnsupportedPrimitive {
                kind: "sprite",
                detail: "no image atlas".into(),
            }
            .code(),
            "W_GPU_UNSUPPORTED_PRIMITIVE"
        );
        assert_eq!(BackendError::Fatal("boom".into()).code(), "E_GPU_FATAL");
    }

    #[test]
    fn unsupported_primitive_is_a_warning_diagnostic() {
        let err = BackendError::UnsupportedPrimitive {
            kind: "sprite",
            detail: "non-icon sprite".into(),
        };
        assert_eq!(err.severity(), Severity::Warning);
        assert!(!err.retryable());
        let d = err.to_diagnostic();
        let v: serde_json::Value = serde_json::from_str(&d.to_json()).expect("json");
        assert_eq!(v["contract"], "ui-contract-v1");
        assert_eq!(v["stage"], "gpu");
        assert_eq!(v["code"], "W_GPU_UNSUPPORTED_PRIMITIVE");
        assert_eq!(v["severity"], "warning");
    }

    #[test]
    fn classify_maps_common_backend_messages() {
        assert!(matches!(
            BackendError::classify("vkAcquireNextImageKHR: VK_ERROR_OUT_OF_DATE_KHR"),
            BackendError::SwapchainOutOfDate
        ));
        assert!(matches!(
            BackendError::classify("context lost during make_current"),
            BackendError::DeviceLost(_)
        ));
        assert!(matches!(
            BackendError::classify("out of memory allocating staging buffer"),
            BackendError::ResourceExhausted(_)
        ));
        assert!(matches!(
            BackendError::classify("shader compile failed"),
            BackendError::ShaderCompile(_)
        ));
        assert!(matches!(
            BackendError::classify("atlas upload failed"),
            BackendError::AtlasUploadFailed(_)
        ));
        assert!(matches!(
            BackendError::classify("something unexpected"),
            BackendError::Fatal(_)
        ));
    }

    #[test]
    fn backend_tiers_match_the_certification_matrix() {
        assert_eq!(backend_tier("metal"), BackendTier::Tier1);
        assert_eq!(backend_tier("gl"), BackendTier::Tier1);
        assert_eq!(backend_tier("software"), BackendTier::Tier1);
        assert_eq!(backend_tier("egl"), BackendTier::Tier2);
        assert_eq!(backend_tier("gles"), BackendTier::Tier2);
        assert_eq!(backend_tier("wgl"), BackendTier::Tier2);
        if cfg!(target_os = "macos") {
            assert_eq!(backend_tier("vulkan"), BackendTier::Tier1);
        } else {
            assert_eq!(backend_tier("vulkan"), BackendTier::Tier2);
        }
        assert_eq!(backend_tier("unknown"), BackendTier::Tier2);
        assert_eq!(BackendTier::Tier1.as_str(), "tier1");
        assert_eq!(BackendTier::Tier2.as_str(), "tier2");
    }

    #[test]
    fn frame_outcome_is_constructible() {
        let presented = FrameOutcome::Presented { frame_ms: 1.5 };
        assert_eq!(presented, FrameOutcome::Presented { frame_ms: 1.5 });
        assert_eq!(
            FrameOutcome::SkippedUnchanged,
            FrameOutcome::SkippedUnchanged
        );
        let recovered = FrameOutcome::Recovered {
            warnings: vec![gpu_warning("W_GPU_BACKEND_DOWNGRADED", "downgraded")],
        };
        assert!(matches!(recovered, FrameOutcome::Recovered { warnings } if warnings.len() == 1));
    }
}
