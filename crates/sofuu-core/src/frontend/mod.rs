// crates/sofuu-core/src/frontend/mod.rs
//
// AI-Native Frontend Engine & Micro-Metaframework.
// Pure Rust JSX/TSX transpiler, embedded micro-runtime, and native unbundled dev server.

#[cfg(feature = "web-legacy")]
pub mod ai_worker;
#[cfg(feature = "web-legacy")]
pub mod build;
#[cfg(feature = "web-legacy")]
pub mod dev_server;
#[cfg(feature = "web-legacy")]
pub mod runtime;
pub mod transpile;
pub mod external_transpiler;

#[cfg(feature = "web-legacy")]
pub use build::{build_app, run_build_cli, run_preview_cli};
#[cfg(feature = "web-legacy")]
pub use dev_server::{DevServerConfig, start_dev_server};
pub use transpile::transpile;
