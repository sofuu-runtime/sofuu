//! sofuu-web — Sofuu's Next.js/Vite-parity web framework layer.
//!
//! File-system routing (app/ + pages/), SSR through QuickJS, file-system API
//! routes and server actions, static build + preview, dev server with HMR, and
//! the opt-in AI routes.

pub mod aot;
pub mod api;
pub mod build;
pub mod compile_web;
pub mod config;
pub mod deps;
pub mod dev;
pub mod http;
pub mod preview;
pub mod proxy;
pub mod qjs;
pub mod router;
pub mod ssr;
pub mod ssr_stream;
pub mod transform;
pub mod ui_runtime;
pub mod util;
pub mod watch;
pub mod ws;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
