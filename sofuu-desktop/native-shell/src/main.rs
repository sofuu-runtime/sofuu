//! `sofuu-desktop-shell` — the native desktop host for the shared v2 app.
//!
//! U7 / Reliability §6.3 option (b): the primary surface is `sofuu_ui_*`,
//! not a WebView. Thread 0 opens the native GPU window (`libsofuu_gpu` via
//! `sofuu-core`'s stable dlopen bridge); thread 1 owns the QuickJS runtime and
//! evaluates the same `v2_ui` bundle the Android app ships. The desktop-only
//! sidebar lives in `app/desktop.js` and is appended by
//! `scripts/v2_ui_bundle.js --desktop`; Android ignores it.
//!
//! The Tauri/React build remains an optional companion (`make desktop-tauri`).

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

use sofuu_core::ui_bridge::{self, UiWindowSpec};
use sofuu_ffi::SofuuRuntime;

mod host_bridge;

const USAGE: &str = "\
Usage: sofuu-desktop-shell [options] [<desktop.bundle.js>]

Options:
  --app <file>         app bundle (default: build/desktop.bundle.js)
  --width <px>         window width in points (default: 1280)
  --height <px>        window height in points (default: 800)
  --theme <mode>       light | dark (default: light)
  --workspace <name>   workspace label shown in the sidebar
  --title <text>       window title (default: Sofuu)
  --device <id>        desktop profile id (diagnostics only; default: macbook-air-13)
  --check              evaluate the bundle headlessly, verify the scene mounts
  --help               print this help

The native shell loads `libsofuu_gpu` through `sofuu-core`; set
`SOFUU_UI_LIB=/path/to/libsofuu_gpu.dylib` when it is not next to the binary.
";

struct Options {
    app: PathBuf,
    width: f32,
    height: f32,
    theme: String,
    workspace: String,
    title: String,
    device: String,
    check: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            app: default_app_path(),
            width: 1280.0,
            height: 800.0,
            theme: "light".to_string(),
            workspace: "workspace".to_string(),
            title: "Sofuu".to_string(),
            device: "macbook-air-13".to_string(),
            check: false,
        }
    }
}

fn default_app_path() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for candidate in [
                dir.join("desktop.bundle.js"),
                dir.join("../Resources/desktop.bundle.js"),
                dir.join("../build/desktop.bundle.js"),
            ] {
                if candidate.exists() {
                    return candidate;
                }
            }
        }
    }
    PathBuf::from("build/desktop.bundle.js")
}

fn parse_args() -> Result<Option<Options>, String> {
    let mut opts = Options::default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let take = |i: &mut usize| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{arg} needs a value"))
        };
        match arg.as_str() {
            "--app" => opts.app = PathBuf::from(take(&mut index)?),
            "--width" => {
                opts.width = take(&mut index)?
                    .parse::<f32>()
                    .map_err(|_| "--width must be a number".to_string())?
                    .max(320.0)
            }
            "--height" => {
                opts.height = take(&mut index)?
                    .parse::<f32>()
                    .map_err(|_| "--height must be a number".to_string())?
                    .max(240.0)
            }
            "--theme" => {
                let value = take(&mut index)?;
                opts.theme = if value == "dark" { "dark" } else { "light" }.to_string();
            }
            "--workspace" => opts.workspace = take(&mut index)?,
            "--title" => opts.title = take(&mut index)?,
            "--device" => opts.device = take(&mut index)?,
            "--check" => opts.check = true,
            "--help" | "-h" => {
                print!("{USAGE}");
                return Ok(None);
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option `{other}`\n\n{USAGE}"));
            }
            other => opts.app = PathBuf::from(other),
        }
        index += 1;
    }
    Ok(Some(opts))
}

/// Host globals the shared `v2_ui` bundle expects. `emu_env.js` maps this into
/// `__v2`; `__sofuu_emu_live` is deliberately absent so `ui.js` does not wrap
/// the app in emulator chrome.
fn prelude(opts: &Options) -> String {
    let device = serde_json::json!({
        "width": opts.width,
        "height": opts.height,
        "scale": 2.0,
        "safe": { "top": 0.0, "bottom": 0.0, "left": 0.0, "right": 0.0 },
        "keyboardHeight": 0.0,
    });
    let options = serde_json::json!({
        "platform": host_platform(),
        "device": opts.device,
        "theme": opts.theme,
        "orientation": "landscape",
        "keyboardOpen": false,
    });
    let props = serde_json::json!({ "workspace": opts.workspace });
    format!(
        "(function(){{var g=globalThis;g.__sofuu_emu_scenario=null;\
         g.__sofuu_emu_props={props};\
         g.__sofuu_emu_slowmo=1;\
         g.__sofuu_emu_options={options};\
         g.__sofuu_emu_device={device};\
         g.__sofuu_desktop_shell=true;\
         var v=g.__v2||(g.__v2={{}});v.hostBridge='queue';v.host={host};}})();",
        props = props,
        options = options,
        device = device,
        host = serde_json::Value::String(host_platform().to_string()),
    )
}

fn host_platform() -> &'static str {
    #[cfg(target_os = "macos")]
    {
        "macos"
    }
    #[cfg(target_os = "windows")]
    {
        "windows"
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        "linux"
    }
}

fn main() -> ExitCode {
    let opts = match parse_args() {
        Ok(Some(opts)) => opts,
        Ok(None) => return ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(2);
        }
    };
    if !opts.app.exists() {
        eprintln!(
            "error: app bundle not found: {}\n       run `make desktop-native-bundle` (node scripts/v2_ui_bundle.js --out build/desktop.bundle.js --desktop sofuu-desktop/native-shell/app/desktop.js)",
            opts.app.display()
        );
        return ExitCode::from(2);
    }
    if opts.check {
        return check_headless(&opts);
    }

    let spec = UiWindowSpec {
        width: opts.width,
        height: opts.height,
        decorations: true,
        resizable: true,
        scale: None,
        corner_radius: 0.0,
        strip: false,
        reticle: false,
        platform: host_platform().to_string(),
        device: opts.device.clone(),
        profiles_json: "[]".to_string(),
        design: None,
        accent: None,
    };
    let app = opts.app.clone();
    let prelude = prelude(&opts);
    let title = opts.title.clone();
    let initial_size = (opts.width, opts.height);
    eprintln!(
        "sofuu-desktop-shell · {} · {}x{} · {} · sofuu_ui_* (no WebView)",
        app.display(),
        opts.width,
        opts.height,
        opts.theme
    );
    ui_bridge::run_with_ui_spec(&title, Some(&spec), move || {
        live_worker(&app, &prelude, initial_size)
    })
}

fn init_runtime(opts: &Options) -> Option<SofuuRuntime> {
    sofuu_core::embed_config::configure(true, None, false);
    let rt = SofuuRuntime::init()?;
    let prelude = prelude(opts);
    if rt.eval_string(&prelude, "<desktop-prelude>") != 0 {
        eprintln!("error: failed to install desktop host globals");
        return None;
    }
    Some(rt)
}

fn eval_app(rt: &SofuuRuntime, opts: &Options) -> i32 {
    sofuu_core::rt::engine::set_eval_drain_budget(60);
    let rc = rt.eval_file(&opts.app.to_string_lossy());
    sofuu_core::rt::engine::set_eval_drain_budget(0);
    if rc != 0 {
        eprintln!("error: app eval failed: {}", opts.app.display());
        return rc;
    }
    rt.run_jobs();
    rc
}

fn check_headless(opts: &Options) -> ExitCode {
    ui_bridge::begin_headless();
    let Some(rt) = init_runtime(opts) else {
        ui_bridge::end_headless();
        println!("desktop-shell-check: eval=failed mounted=false layout=none");
        return ExitCode::FAILURE;
    };
    let result = eval_app(&rt, opts);
    let base = ui_bridge::headless_take_patches().join("\n");
    let mut drawer = String::new();
    if result == 0 {
        // Exercise the drawer route: desktop must consume it (sidebar stays,
        // no drawer scene), while the phone layout must actually open it.
        let _ = rt.eval_string(
            "if (globalThis.SofuuV2 && SofuuV2.shell && SofuuV2.shell.openDrawer) SofuuV2.shell.openDrawer();",
            "<desktop-drawer-check>",
        );
        rt.run_jobs();
        drawer = ui_bridge::headless_take_patches().join("\n");
    }
    let mounted = ui_bridge::headless_mounted();
    ui_bridge::end_headless();

    let desktop = opts.width >= 820.0;
    let sidebar = base.contains("desktop_sidebar");
    let menu_btn = base.contains("tb_menu");
    let drawer_item = drawer.contains("drawer_home");
    let layout_ok = if desktop {
        sidebar && drawer.contains("desktop_sidebar") && !drawer_item
    } else {
        !sidebar && menu_btn && drawer_item
    };
    let scene_nodes = base.matches("\"id\"").count();
    println!(
        "desktop-shell-check: eval={} mounted={} layout={} sidebar={} menu_btn={} drawer={} node_refs={}",
        if result == 0 { "ok" } else { "failed" },
        mounted,
        if desktop { "desktop" } else { "phone" },
        sidebar,
        menu_btn,
        drawer_item,
        scene_nodes
    );
    if result == 0 && mounted && layout_ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn live_worker(app: &Path, prelude: &str, initial_size: (f32, f32)) -> i32 {
    sofuu_core::embed_config::configure(true, None, false);
    let Some(rt) = SofuuRuntime::init() else {
        eprintln!("error: sofuu runtime init failed");
        return 1;
    };
    if rt.eval_string(prelude, "<desktop-prelude>") != 0 {
        eprintln!("error: failed to install desktop host globals");
        return 1;
    }
    sofuu_core::rt::engine::set_eval_drain_budget(60);
    let rc = rt.eval_file(&app.to_string_lossy());
    sofuu_core::rt::engine::set_eval_drain_budget(0);
    if rc != 0 {
        eprintln!("error: app eval failed: {}", app.display());
        return rc;
    }
    rt.run_jobs();
    pump_events(&rt, initial_size)
}

fn screen_size(reply: &str) -> Option<(f32, f32)> {
    let value: serde_json::Value = serde_json::from_str(reply).ok()?;
    let screen = value.get("window")?.get("screen")?;
    Some((
        screen.get("w")?.as_f64()? as f32,
        screen.get("h")?.as_f64()? as f32,
    ))
}

/// Forward native UI events into the JS pump and keep the libuv loop turning.
/// This is the same contract `sofuu ui emu` uses, minus the emulator chrome.
fn pump_events(rt: &SofuuRuntime, initial_size: (f32, f32)) -> i32 {
    let ctx = rt.engine_ctx() as *mut sofuu_ffi::qjs::JSContext;
    let mut closed = false;
    let mut last_size = initial_size;
    let mut last_probe = Instant::now();
    let mut last_host_poll = Instant::now();
    while !closed && !ui_bridge::window_closed() {
        let alive = sofuu_core::rt::event_loop::sofuu_loop_alive();
        let timeout = if alive { 8 } else { 100 };
        let mut events = Vec::new();
        match ui_bridge::wait_event_raw(timeout) {
            Ok(Some(first)) => events.push(first),
            Ok(None) => {}
            Err(_) => break,
        }
        while let Ok(Some(more)) = ui_bridge::poll_event_raw() {
            events.push(more);
        }
        for json in &events {
            if json.contains("\"window_closed\"") {
                closed = true;
            }
            ui_bridge::queue_host_event(json);
        }
        if !events.is_empty() {
            let _ = rt.eval_string(
                "if (globalThis.sofuu && sofuu.ui && sofuu.ui.pump) sofuu.ui.pump();",
                "<desktop-pump>",
            );
        }
        /* Rebuild the route tree when the native window changes size: the v2
         * screens size text from `__v2.w`, and `InputEvent::Resize` only
         * relayouts the existing tree. The GPU thread owns the answer, so ask
         * it at most four times a second instead of guessing from the scene. */
        let mut resized = false;
        if last_probe.elapsed() >= Duration::from_millis(250) {
            last_probe = Instant::now();
            if let Ok(reply) = ui_bridge::command_raw("{\"cmd\":\"window\"}") {
                if let Some((w, h)) = screen_size(&reply) {
                    if w > 1.0
                        && h > 1.0
                        && ((w - last_size.0).abs() > 0.5 || (h - last_size.1).abs() > 0.5)
                    {
                        last_size = (w, h);
                        resized = true;
                        let script = format!(
                            "(function(){{var g=globalThis;if(g.__v2){{g.__v2.w={w};g.__v2.h={h};}}\
                             if(g.SofuuV2&&typeof g.SofuuV2.mount==='function')g.SofuuV2.mount();}})();"
                        );
                        let _ = rt.eval_string(&script, "<desktop-resize>");
                    }
                }
            }
        }
        /* The shared v2 screens enqueue `{id, action, args}` through
         * `__sofuu_host_queue`; service it on this thread (the only JS owner)
         * at a bounded cadence so idle frames stay cheap. */
        if last_host_poll.elapsed() >= Duration::from_millis(50) {
            last_host_poll = Instant::now();
            host_bridge::poll(rt, last_size.0, last_size.1);
        }
        if !events.is_empty() || alive || resized {
            // SAFETY: ctx belongs to this runtime thread.
            unsafe { sofuu_core::rt::event_loop::sofuu_loop_tick_nb(ctx) };
            rt.run_jobs();
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn screen_size_reads_the_gpu_window_reply() {
        let reply =
            r#"{"window":{"screen":{"x":10.0,"y":28.0,"w":1280.0,"h":800.0},"strip":{"w":0.0}}}"#;
        assert_eq!(screen_size(reply), Some((1280.0, 800.0)));
        assert_eq!(screen_size(r#"{"window":null}"#), None);
        assert_eq!(screen_size("not json"), None);
    }

    #[test]
    fn prelude_seeds_the_device_the_v2_adapter_reads() {
        let mut opts = Options::default();
        opts.width = 1440.0;
        opts.height = 900.0;
        opts.theme = "dark".to_string();
        opts.workspace = "repo".to_string();
        let js = prelude(&opts);
        assert!(js.contains("\"width\":1440.0"));
        assert!(js.contains("\"height\":900.0"));
        assert!(js.contains("\"theme\":\"dark\""));
        assert!(js.contains("\"workspace\":\"repo\""));
        assert!(js.contains("__sofuu_emu_device"));
        assert!(js.contains("__sofuu_desktop_shell=true"));
        assert!(!js.contains("__sofuu_emu_live"));
    }

    #[test]
    fn desktop_shell_prelude_enables_the_device_agent_branch() {
        let Some(rt) = SofuuRuntime::init() else {
            return;
        };
        let sessions = include_str!(
            "../../../sofuu-android-v-2/app/src/main/assets/v2_ui/sessions.js"
        );
        assert_eq!(
            rt.eval_string(sessions, "<v2-sessions.js>"),
            0,
            "sessions.js did not evaluate"
        );
        // The desktop prelude fills __sofuu_emu_device for layout geometry and
        // sets __sofuu_desktop_shell; only the latter may flip deviceAgent().
        let probe = r#"(function(){var g=globalThis;
            g.__v2={host:'macos'};
            g.__sofuu_emu_device={device:'macbook-air-13'};
            g.sofuu.agent.run=function(){return Promise.resolve({answer:'x'});};
            var s=g.SofuuV2.sessions;
            function title(){s.state.list.length=0;s.state.active=null;s.ensure();return s.current().title;}
            g.__sofuu_desktop_shell=true;var desktop=title();
            delete g.__sofuu_desktop_shell;var emu=title();
            g.__sofuu_desktop_shell=false;var emuFlag=title();
            return JSON.stringify({desktop:desktop,emu:emu,emuFlag:emuFlag});})()"#;
        let raw = rt
            .eval_string_value(probe)
            .expect("deviceAgent probe returned no value");
        let seen: serde_json::Value = serde_json::from_str(&raw).expect("probe JSON");
        assert_eq!(seen["desktop"], "New chat");
        assert_eq!(seen["emu"], "GPU parity review");
        assert_eq!(seen["emuFlag"], "GPU parity review");
    }
}
