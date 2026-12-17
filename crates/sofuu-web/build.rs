// Force-link the C-ABI symbols exported by sofuu-core's engine module.
// sofuu-ffi declares them as `extern "C"`, but a Rust rlib only pulls object
// files that are referenced; the web worker pool calls sofuu_init() through
// SofuuRuntime::init().
fn main() {
    let syms = [
        "sofuu_init",
        "sofuu_init_micro",
        "sofuu_engine_ctx",
        "sofuu_get_engine",
        "sofuu_eval_string",
        "sofuu_eval_file",
        "sofuu_run_jobs",
        "sofuu_destroy",
    ];
    for sym in syms {
        // Link flags apply to the binary only. Applying them to integration
        // tests (which drive the compiled binary over TCP and never reference
        // sofuu_web's rlibs) makes ld fail on the forced undefined symbols.
        if cfg!(target_os = "macos") {
            println!("cargo:rustc-link-arg-bins=-Wl,-u,_{sym}");
        } else if cfg!(target_os = "linux") {
            println!("cargo:rustc-link-arg-bins=-Wl,--undefined={sym}");
        }
    }
    println!("cargo:rerun-if-changed=build.rs");
}
