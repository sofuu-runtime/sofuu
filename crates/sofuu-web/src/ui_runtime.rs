//! The combined browser UI runtime (core ui.js + sofuu-web extensions).

use std::sync::OnceLock;

pub fn ui_js() -> String {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            let mut s = sofuu_core::frontend::runtime::get_ui_js();
            s.push('\n');
            s.push_str(include_str!("assets/ui_ext.js"));
            s
        })
        .clone()
}
