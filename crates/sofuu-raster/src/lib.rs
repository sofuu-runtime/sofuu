//! Deterministic software rasterizer for `sofuu_ui::DrawList`.
//!
//! This is the headless reference path: no `NSWindow`, `wl_surface`, `HWND`,
//! swapchain or screenshot permission. It mirrors the GPU shaders closely
//! enough that PNGs are visually faithful (rounded SDF quads, gradients,
//! borders, soft shadows, ribbons, AA strokes, SDF glyphs, paged RGBA8 colour
//! emoji) while remaining available in every CI container.
//!
//! `sofuu-emu` uses it as its default capture backend. `sofuu-gpu` uses it as
//! an explicit fallback for headless captures when the host has no working GPU
//! compiler (`SOFUU_GPU_SOFTWARE_CAPTURE=1`), so a broken driver does not turn
//! every journey into `E_UI_NO_GPU`.
//!
//! Metadata returned by callers reports `renderer: "software"` so the chosen
//! path is never ambiguous.

pub mod image;
pub mod raster;

pub use image::RgbaImage;
pub use raster::{rasterize, rasterize_into, RasterStats, Transform};
